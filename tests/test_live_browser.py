"""Offline browser rollout tests. Opt in to the real Chrome fixture with FIGGIE_BROWSER_TESTS=1."""

import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, Mock

from figgie_bot.models.actions import TakeAction
from figgie_bot.models.common import Side, Suit
from imitation_learning.strategy_rl.live_rewards import validate_round
from imitation_learning.strategy_rl.live_browser import _play_round, _run_page


GAME = dict(matchId="fixture", round=1)
STATUS = dict(error="", closedMatch=None, endedMatch=None, inLobby=False, pending=0)
TAKE = TakeAction(suit=Suit.CLUBS, side=Side.OFFER, price=7)


class BrowserLoopTests(IsolatedAsyncioTestCase):
    async def test_closed_without_reveal(self):
        page = AsyncMock()
        page.evaluate.return_value = {"status": dict(STATUS, closedMatch="fixture")}
        with self.assertRaisesRegex(RuntimeError, "without a final reveal"):
            await _play_round(page, GAME, Mock(), 0)

    async def test_stale_submission_drops_only_unsubmitted_action(self):
        state = dict(
            **GAME, playerSeats=list(range(4)), tradeCount=0, schemaVersion=1,
            self=dict(seatId=0, cash=300, hand=dict(spades=2, hearts=2, clubs=3, diamonds=3)),
            quotes={s.value: dict(offer=None, bid=None, lastPrice=None) for s in Suit},
            recentTrades=[], timeRemainingSeconds=230,
        )
        page = AsyncMock()
        page.evaluate.side_effect = [
            dict(status=STATUS, state=state), False,
            dict(status=dict(STATUS, endedMatch="fixture", pending=1)),
            dict(status=dict(STATUS, endedMatch="fixture")),
        ]
        decide = Mock(return_value=[TAKE])
        await _play_round(page, GAME, decide, 0)
        decide.discard.assert_called_once_with()
        self.assertEqual(page.evaluate.await_count, 4)

    async def test_game_timeout_cancels_pending_step(self):
        page = AsyncMock()
        page.evaluate.return_value = dict(status=STATUS)
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(_play_round(page, GAME, Mock(), 1), 0.01)

    @skipUnless(os.environ.get("FIGGIE_BROWSER_TESTS") == "1", "requires Playwright and installed Chrome")
    async def test_private_chromium_fixture(self):
        from playwright.async_api import async_playwright
        import pyarrow.parquet as pq
        from imitation_learning.data_collection.format_recordings import convert
        from imitation_learning.strategy_rl.live_export import export_verified

        fixture = Path(__file__).parent / "browser" / "fixtures" / "training.html"
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(channel="chrome")
            try:
                for omit in [False, True]:
                    with TemporaryDirectory() as directory:
                        args = SimpleNamespace(recordings=directory, round_timeout=5, decision_interval=0.2)
                        page = await browser.new_page(service_workers="block")
                        await page.route("**/*", lambda route: route.fulfill(path=fixture))
                        await page.add_init_script(f"window.omitReveal = {json.dumps(omit)}")
                        decide = Mock(return_value=[TAKE])
                        if omit:
                            with self.assertRaisesRegex(RuntimeError, "Missing complete final hands"):
                                await _run_page(page, args, decide)
                        else:
                            path = await _run_page(page, args, decide)
                            rows = [json.loads(line) for line in path.read_text().splitlines()][1:]
                            self.assertEqual([row["event"] for row in rows], [
                                "onEventSetTradeValue", "onEventCompleteTrade", "onEventClearTradeValue",
                                "onMatchStateChanged", "onRoundEnded",
                            ])
                            self.assertIs(rows[1]["actorIsBot"], False)
                            self.assertFalse(await page.evaluate("figgieBot.status().armed"))
                            states = [call.args[0] for call in decide.call_args_list]
                            self.assertEqual(validate_round(path, states), (83.0,))
                            exported = export_verified(path, Path(directory) / "data")
                            table = Path(directory) / "game.parquet"
                            status, count, detail = convert((exported, table, True))
                            self.assertEqual((status, count), ("converted", 1), detail)
                            self.assertEqual(pq.read_table(table)["bot_id"].to_pylist(), [1])
                        await page.close()
            finally:
                await browser.close()
