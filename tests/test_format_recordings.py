from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pyarrow.parquet as pq

from figgie_bot.models.market import MarketState
from imitation_learning.data_collection.format_recordings import (
    CANCEL, CLEAR, FILL, QUOTE, SUITS, convert, schema,
)
from imitation_learning.strategy_rl.live_export import export_verified
from imitation_learning.strategy_rl.live_rewards import validate_round


def recording(*, active):
    key = {"matchId": "MatchFixture", "round": 1}
    entries = [dict(schemaVersion=2, **key)]
    hands = [dict(spades=3, clubs=clubs, diamonds=5 - clubs, hearts=2) for clubs in (2, 3, 3, 2)]
    reveal = [dict(seatId=i, isBot=i != 0, startingHand=hand.copy(), currentHand=hand)
              for i, hand in enumerate(hands)]
    balances = [300] * 4
    book = {suit: dict(bid=None, offer=None) for suit in SUITS}
    history = []
    initial = MarketState.from_wire(dict(
        schemaVersion=1, **key, playerSeats=list(range(4)), tradeCount=0,
        self=dict(seatId=0, cash=300, hand=hands[0].copy()),
        quotes={suit: dict(**sides, lastPrice=None) for suit, sides in book.items()},
        recentTrades=[], timeRemainingSeconds=240,
    ))

    def record(event, payload, **extra):
        seq = len(entries)
        entry = dict(**key, seq=seq, clientId="fixture", event=event, payload=payload,
                     at=f"2026-12-31T12:00:{seq:02}Z", **extra)
        if active and event in (QUOTE, CANCEL, CLEAR, FILL):
            entry["observation"] = dict(book=deepcopy(book), timeRemainingSeconds=240 - seq,
                                        roundElapsedMs=seq * 1000, msSincePrevMarketEvent=1000)
        entries.append(entry)

    def quote(suit, side, price, seat, quote_id):
        order = dict(seatId=seat, price=price, tradeId=quote_id)
        record(QUOTE, dict(**order, suit=suit, type=side))
        book[suit][side] = order

    def fill(suit, side, buyer, seller):
        order = book[suit][side]
        price = order["price"]
        # Final history, rather than the adapter's attribution, gives the taker.
        record(FILL, dict(suit=suit, price=price, tradeid=order["tradeId"],
                          traderIds=dict(buyer=buyer, seller=seller)))
        hands[buyer][suit] += 1
        hands[seller][suit] -= 1
        balances[buyer] -= price
        balances[seller] += price
        players = [dict(name=str(i), seatId=i, chipCount=balances[i], currentHand=hand.copy())
                   for i, hand in enumerate(hands)]
        trade = dict(type="trade", suit=suit, price=price, timestamp=240 - (len(entries) - 1),
                     buyer=dict(seatId=buyer), seller=dict(seatId=seller), players=players)
        if not active:
            trade["tradeRow"] = deepcopy(book)
        history.insert(0, trade)
        for sides in book.values():
            sides.update(bid=None, offer=None)

    quote("spades", "offer", 6, 1, "bot-offer")
    if not active:
        quote("hearts", "offer", 9, 3, "clear-on-fill")
    fill("spades", "offer", 0 if active else 2, 1)
    if active:
        quote("clubs", "bid", 7, 0, "learner-bid")
        fill("clubs", "bid", 0, 2)
        quote("diamonds", "bid", 3, 0, "learner-cancel")
        record(CANCEL, dict(suit="diamonds", seatId=0))
        book["diamonds"]["bid"] = None
        quote("hearts", "bid", 2, 3, "clear-me")
        record(CLEAR, dict(suit="hearts", type="bid"))
        book["hearts"]["bid"] = None

    quote("spades", "bid", 5, 1, "bot-cancel")
    record(CANCEL, dict(suit="spades", seatId=1))
    record("onMatchStateChanged", dict(matchState=3, newTradeHistory=history))
    payouts = {"0": 80, "1": 80, "2": 20, "3": 20} if active else {"0": 20, "1": 80, "2": 80, "3": 20}
    record("onRoundEnded", dict(payouts=payouts), revealedHands=reveal)
    return entries, initial


class FormatRecordingTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "round.jsonl"
        self.output = self.source.with_suffix(".parquet")

    def write_recording(self, entries):
        self.source.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")

    def test_verified_live_round_formats_only_bot_actions(self):
        entries, initial = recording(active=True)
        self.write_recording(entries)
        self.assertEqual(validate_round(self.source, [initial]), (17.0,))
        exported = export_verified(self.source, self.source.parent / "data")

        self.assertEqual(convert((exported, self.output, True)), ("converted", 5, exported.name))
        table = pq.read_table(self.output)
        self.assertEqual(table.schema, schema())
        rows = table.to_pylist()
        self.assertEqual([(row["seq_id"], row["bot_id"], row["action_type"]) for row in rows], [
            (1, 1, "quote"), (4, 2, "take"), (7, 3, "quote"), (9, 1, "quote"), (10, 1, "cancel"),
        ])
        take = rows[1]
        self.assertEqual((take["maker_seat_id"], take["taker_seat_id"]), (0, 2))
        self.assertEqual((take["clubs_bid_price"], take["clubs_bid_quote_id"]), (7, "learner-bid"))
        self.assertEqual((take["cash"], take["post_action_cash"], take["hand_clubs"]), (300, 307, 3))
        self.assertEqual((take["spades_last_fill_price"], take["spades_ms_since_last_fill"]), (6, 2000))
        self.assertEqual((rows[3]["cash"], rows[3]["hand_spades"]), (306, 2))
        self.assertEqual((rows[4]["action_side"], rows[4]["action_quote_id"]), ("bid", "bot-cancel"))

    def test_fallback_book_removes_cleared_and_cancelled_quotes(self):
        entries, _ = recording(active=True)
        for seq in (4, 7, 9):
            entries[seq].pop("observation")
        self.write_recording(entries)

        self.assertEqual(convert((self.source, self.output, False)), ("converted", 5, self.source.name))
        rows = pq.read_table(self.output).to_pylist()
        self.assertEqual(rows[1]["action_quote_id"], "learner-bid")
        self.assertIsNone(rows[2]["diamonds_bid_price"])
        self.assertIsNone(rows[3]["hearts_bid_price"])
        self.assertEqual(convert((self.source, self.output, True))[0], "error")

    def test_older_collector_history_without_observations_formats(self):
        entries, _ = recording(active=False)
        self.write_recording(entries)

        self.assertEqual(convert((self.source, self.output, False)), ("converted", 5, self.source.name))
        rows = pq.read_table(self.output).to_pylist()
        self.assertEqual([row["action_type"] for row in rows], ["quote", "quote", "take", "quote", "cancel"])
        take = rows[2]
        self.assertEqual((take["maker_seat_id"], take["taker_seat_id"]), (1, 2))
        self.assertEqual((take["spades_ask_price"], take["time_remaining_s"]), (6, 237))
        self.assertEqual(take["hearts_ask_quote_id"], "clear-on-fill")
        self.assertIsNone(rows[3]["hearts_ask_quote_id"])
        self.assertIsNone(take["round_elapsed_ms"])
