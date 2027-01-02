"""One private, actively traded Playwright round per isolated Chromium session."""

import asyncio
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from figgie_bot.models.market import MarketState
from figgie_bot.recording import RecordingStore
from imitation_learning.data_collection.collect import ORIGIN, RELAY, ROOT, complete_reveal, open_lobby


_guest_login = asyncio.Lock()


async def _play_round(page, game, decide, interval):
    """Sample only visible state. A submitted order can still lose the race to a fill."""
    while True:
        frame = await page.evaluate("figgieBot.trainingStep()")
        status = frame["status"]
        if status["error"]:
            raise RuntimeError(f"Recording failed: {status['error']}")
        if status["endedMatch"] == game["matchId"]:
            if not status["pending"]:
                return
            await asyncio.sleep(0.1)
            continue
        if status["closedMatch"] or status["inLobby"] or status["endedMatch"]:
            raise RuntimeError("Match closed or changed without a final reveal")
        if "state" not in frame:
            await asyncio.sleep(0.25)
            continue
        wire = frame["state"]
        if (wire["matchId"], wire["round"]) != (game["matchId"], game["round"]):
            raise RuntimeError("Unexpected market identity")
        state = MarketState.from_wire(wire)
        if sorted(state.player_seats) != [0, 1, 2, 3] or state.self.seat_id not in state.player_seats:
            raise RuntimeError("Expected four active seats")
        actions = decide(state)
        if len(actions) > 1:
            raise ValueError("Expected at most one live PPO action")
        if actions:
            action = actions[0].model_dump(mode="json", by_alias=True)
            submitted = await page.evaluate("a => figgieBot.submitTrainingAction(a)", action)
            if submitted is False:
                # A market event invalidated the snapshot during inference.
                # Keep observed transfers, but never credit this unsubmitted action.
                decide.discard()
            elif submitted is not True:
                raise RuntimeError("No confirmation of local action submission")
        await asyncio.sleep(interval)


async def _run_page(page, args, decide):
    directory = Path(args.recordings) / uuid4().hex
    store = RecordingStore(directory)
    reveals = {}

    async def save(source, recording):
        frame = source["frame"]
        if frame != page.main_frame or not frame.url.startswith(ORIGIN + "/"):
            raise ValueError("Unexpected recording origin")
        result = await asyncio.to_thread(store.append, recording)
        entry = recording["entry"]
        if entry["event"] == "onRoundEnded":
            key = recording["matchId"], recording["round"]
            reveals[key] = (directory / result["file"], complete_reveal(entry))
        return result

    page.set_default_timeout(45_000)
    await page.expose_binding("saveFiggieEvent", save)
    await page.add_init_script(RELAY)
    async with _guest_login:
        await asyncio.wait_for(open_lobby(page, "Trader" + uuid4().hex[:8]), 120)
    await page.add_script_tag(path=ROOT / "browser" / "adapter.js")
    game = await asyncio.wait_for(page.evaluate("figgieBot.startTrainingGame()"), 120)
    await asyncio.wait_for(_play_round(page, game, decide, args.decision_interval), args.round_timeout)
    path, complete = reveals.get((game["matchId"], game["round"]), (None, False))
    if not complete:
        raise RuntimeError(f"Missing complete final hands for {game['matchId']}")
    # The round is durable. A missing post-game button must not lose a valid sample.
    with suppress(Exception):
        await asyncio.wait_for(page.evaluate("id => figgieBot.finishCollectionGame(id)", game["matchId"]), 15)
    return path


async def run_game(args, decide) -> Path:
    """Return a candidate JSONL for settlement verification, or raise for this game only."""
    from playwright.async_api import async_playwright

    if args.decision_interval < 0.1:
        raise ValueError("Decisions must be at least 100 ms apart")
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            headless=not args.headed,
            channel=args.channel,
            args=["--disable-background-timer-throttling", "--disable-renderer-backgrounding"],
        )
        try:
            context = await browser.new_context()
            try:
                page = await context.new_page()
                return await _run_page(page, args, decide)
            finally:
                with suppress(Exception):
                    await asyncio.wait_for(context.close(), 10)
        finally:
            with suppress(Exception):
                await asyncio.wait_for(browser.close(), 10)
