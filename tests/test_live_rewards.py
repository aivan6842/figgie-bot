from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from figgie_bot.models.market import MarketState
from imitation_learning.strategy_rl.live_rewards import validate_round


def write_round(path: Path, match_id="MatchFixture", suit="spades") -> list[MarketState]:
    """Three decisions around a buy at 4 and sale at 7, in the selected suit."""
    seats = range(4)
    hands = [
        dict(spades=3, clubs=clubs, hearts=2, diamonds=5 - clubs)
        for clubs in (2, 3, 3, 2)
    ]
    # Spades has 12, so clubs pays the 100-chip majority bonus to seats 1 and 2.
    reveal = [dict(seatId=i, isBot=i != 0, startingHand=h.copy(), currentHand=h)
              for i, h in enumerate(hands)]
    balances = [300] * 4
    quotes = {suit: dict(bid=None, offer=None, lastPrice=None) for suit in hands[0]}
    rows = [dict(schemaVersion=2, matchId=match_id, round=1)]
    history, recent = [], []

    def record(event, payload, **extra):
        rows.append(dict(matchId=match_id, round=1, seq=len(rows), clientId="client",
                         event=event, payload=payload, **extra))

    def decision():
        return MarketState.from_wire(dict(
            schemaVersion=1, playerSeats=list(seats), tradeCount=len(history),
            self=dict(seatId=0, cash=balances[0], hand=hands[0]), quotes=quotes,
            recentTrades=recent, timeRemainingSeconds=240 - len(history),
        ))

    decisions = [decision()]
    for buyer, seller, price in ((0, 1, 4), (1, 0, 7)):
        hands[buyer][suit] += 1
        hands[seller][suit] -= 1
        balances[buyer] -= price
        balances[seller] += price
        record("onEventCompleteTrade", dict(suit=suit, price=price,
                                          traderIds=dict(buyer=buyer, seller=seller)))
        players = [dict(name=str(i), seatId=i, chipCount=balances[i], currentHand=hands[i].copy())
                   for i in seats]
        history.insert(0, dict(type="trade", suit=suit, price=price, players=players,
                               buyer=dict(seatId=buyer), seller=dict(seatId=seller)))
        recent.insert(0, dict(suit=suit, buyer=buyer, seller=seller, price=price,
                              timeRemainingSeconds=240 - len(history)))
        decisions.append(decision())
    record("onMatchStateChanged", dict(matchState=3, newTradeHistory=history))
    record("onRoundEnded", dict(payouts={"0": 20, "1": 80, "2": 80, "3": 20}), revealedHands=reveal)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return decisions


class LiveRewardTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "game.jsonl"
        self.states = write_round(self.path)

    def test_spread_is_earned_once_and_terminal_total_matches(self):
        self.assertEqual(validate_round(self.path, self.states), (-34, 7, 0))
        self.assertEqual(validate_round(self.path, self.states, reward_mode="realized"), (0, 0, -27))
        self.assertEqual(validate_round(self.path, self.states[:1]), (-27,))

    def test_goal_trade_crosses_majority_threshold(self):
        states = write_round(self.path, suit="clubs")
        # Trading into a tie earns 30 in goal cards and half the 100-chip bonus.
        self.assertEqual(validate_round(self.path, states), (26, -53, 0))

    def test_reject_partial_or_inconsistent_round(self):
        original = list(map(json.loads, self.path.read_text().splitlines()))
        for change in (
            lambda rows: rows.pop(),
            lambda rows: rows[-1]["revealedHands"].pop(0),
            lambda rows: rows[-1]["revealedHands"][2]["currentHand"].pop("spades"),
            lambda rows: rows[-1]["payload"]["payouts"].update({"0": 80, "1": 20}),
            lambda rows: rows.pop(1),
            lambda rows: rows[1]["payload"].update(price=1),
            lambda rows: rows[-2]["payload"]["newTradeHistory"][0]["players"][1].update(chipCount=300),
            lambda rows: rows[2].update(clientId="reconnected"),
            lambda rows: rows[2].update(matchId="other"),
            lambda rows: rows[2].update(seq=1),
        ):
            rows = deepcopy(original)
            change(rows)
            self.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_round(self.path, self.states)

    def test_reject_decisions_with_stale_snapshots(self):
        with self.assertRaises(ValueError):
            validate_round(self.path, self.states[::-1])
        with self.assertRaises(ValueError):
            validate_round(self.path, [self.states[1].model_copy(update={"recent_trades": ()})])
        with self.assertRaises(ValueError):
            validate_round(self.path, [self.states[2].model_copy(update={"self": self.states[0].self})])
