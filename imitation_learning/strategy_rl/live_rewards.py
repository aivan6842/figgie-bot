"""Verify a private four-player game before releasing any PPO rewards."""

from collections.abc import Sequence
import json
from pathlib import Path

from figgie_bot.models.market import MarketState

from .environment import (
    ANTE, INITIAL_HAND_SIZE, PARTNER_SUIT, SEATS, STARTING_CASH, SUIT_COUNTS,
    expected_seat_payout, pool_shares,
)
from .observation import SUITS

SEAT_IDS = set(range(SEATS))


def _by_seat(players):
    indexed = {player["seatId"]: player for player in players}
    if (len(players) != SEATS or set(indexed) != SEAT_IDS
            or any(type(seat) is not int for seat in indexed)):
        raise ValueError("Expected four distinct seats")
    return [indexed[i] for i in range(SEATS)]


def _hand(cards):
    if set(cards) != set(SUITS) or any(type(n) is not int or n < 0 for n in cards.values()):
        raise ValueError("Incomplete or invalid hand")
    return cards.copy()


def _recording(path):
    with Path(path).open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
        if header["schemaVersion"] != 2 or not header["matchId"] or header["round"] != 1:
            raise ValueError("Expected a fresh schema-2 first round")
        fills, history, end = [], None, None
        last_seq, client = 0, None
        for line in stream:
            row = json.loads(line)
            if (row["matchId"] != header["matchId"] or row["round"] != header["round"]
                    or not row["clientId"] or client not in (None, row["clientId"])
                    or type(row["seq"]) is not int or row["seq"] <= last_seq):
                raise ValueError("Mixed or out-of-order recording")
            last_seq, client = row["seq"], row["clientId"]
            event = row["event"]
            if "disconnect" in event.lower() or "reconnect" in event.lower():
                raise ValueError("Interrupted connection")
            if event == "onEventCompleteTrade":
                if end is not None or history is not None:
                    raise ValueError("Fill after settlement")
                fills.append(row["payload"])
            elif event == "onMatchStateChanged" and row["payload"]["matchState"] == 3:
                if history is not None:
                    raise ValueError("Duplicate final history")
                history = row["payload"]["newTradeHistory"]
            elif event == "onRoundEnded":
                if end is not None:
                    raise ValueError("Duplicate reveal")
                end = row
    if end is None or history is None:
        raise ValueError("Missing final reveal or trade history")
    trades = [trade for trade in reversed(history) if trade["type"] == "trade"]
    if len(fills) != len(trades) or not trades:
        # Seat-to-name mapping for the payout only exists in the trade snapshots.
        raise ValueError("Missing or inconsistent recorded fills")
    return fills, trades, end


def _replay(path, learner):
    fills, trades, end = _recording(path)
    reveal = _by_seat(end["revealedHands"])
    if any(p["isBot"] is not (i != learner) for i, p in enumerate(reveal)):
        raise ValueError("Expected the learner and three bots")
    hands = [_hand(p["startingHand"]) for p in reveal]
    totals = [sum(h[suit] for h in hands) for suit in SUITS]
    if sorted(totals) != list(SUIT_COUNTS) or any(sum(h.values()) != INITIAL_HAND_SIZE for h in hands):
        raise ValueError("Invalid opening deal")
    goal = SUITS[PARTNER_SUIT[totals.index(12)]]
    cash = [STARTING_CASH - ANTE] * SEATS
    names = [p["name"] for p in _by_seat(trades[0]["players"])]
    if not all(isinstance(name, str) and name for name in names):
        raise ValueError("Missing player names for payout verification")

    def holdings():
        return [hand[goal] for hand in hands]

    def snapshot():
        mark = cash[learner] - STARTING_CASH + expected_seat_payout(holdings(), learner)
        return hands[learner].copy(), cash[learner], mark

    snapshots, transfers = [snapshot()], []
    for fill, trade in zip(fills, trades):
        suit, price = trade["suit"], trade["price"]
        buyer, seller = trade["buyer"]["seatId"], trade["seller"]["seatId"]
        if (suit not in SUITS or type(price) is not int or not 1 <= price <= 99
                or type(buyer) is not int or type(seller) is not int
                or buyer == seller or not {buyer, seller} <= SEAT_IDS):
            raise ValueError("Invalid fill")
        identity = (suit, price, buyer, seller)
        if identity != (fill["suit"], fill["price"], fill["traderIds"]["buyer"], fill["traderIds"]["seller"]):
            raise ValueError("Recorded fill disagrees with settlement")
        transfers.append(identity)
        hands[buyer][suit] += 1
        hands[seller][suit] -= 1
        cash[buyer] -= price
        cash[seller] += price
        if cash[buyer] < 0 or hands[seller][suit] < 0:
            raise ValueError("Unfunded trade")
        for i, player in enumerate(_by_seat(trade["players"])):
            if (player["name"] != names[i] or _hand(player["currentHand"]) != hands[i]
                    or type(player["chipCount"]) is not int or player["chipCount"] != cash[i]):
                raise ValueError("Replayed holdings or balances disagree with trade history")
        snapshots.append(snapshot())

    if hands != [_hand(p["currentHand"]) for p in reveal]:
        raise ValueError("Replayed holdings disagree with final reveal")
    payouts = end["payload"]["payouts"]
    if (len(payouts) != SEATS or set(payouts) != set(names)
            or any(type(n) is not int for n in payouts.values()) or sum(payouts.values()) != SEATS * ANTE):
        raise ValueError("Invalid payout roster or pot")
    for name, (whole, remainder) in zip(names, pool_shares(holdings())):
        if payouts[name] != whole and not (remainder and payouts[name] == whole + 1):
            raise ValueError("Payouts disagree with goal and final holdings")
    profit = cash[learner] + payouts[names[learner]] - STARTING_CASH
    return snapshots, transfers, float(profit)


def validate_round(
    path: Path, decisions: Sequence[MarketState], *, reward_mode: str = "dense",
) -> tuple[float, ...]:
    """Return per-decision chips only after full replay, or reject the whole round.

    Decision i receives changes through the next observed trade count. The first
    mark includes the opening deal and ante. The last uses the exact paid amount.
    Buying then reselling a non-goal card therefore earns precisely the spread.
    """
    if not decisions or reward_mode not in ("realized", "dense"):
        raise ValueError("Expected decisions and a supported reward mode")
    learner = decisions[0].self.seat_id
    try:
        snapshots, transfers, profit = _replay(path, learner)
    except (KeyError, TypeError, IndexError, AttributeError, OSError) as exc:
        raise ValueError("Incomplete or malformed live recording") from exc
    last = 0
    marks = []
    for state in decisions:
        count = state.trade_count
        if (state.self.seat_id != learner or set(state.player_seats) != SEAT_IDS
                or count is None or not last <= count <= len(transfers)):
            raise ValueError("Decision does not match the round or trade sequence")
        hand, cash, mark = snapshots[count]
        if hand != state.self.hand.model_dump() or cash != state.self.cash:
            raise ValueError("Decision hand or cash disagrees with replay")
        recent = [(t.suit.value, t.price, t.buyer, t.seller) for t in state.recent_trades]
        if recent != transfers[max(0, count - 30):count][::-1]:
            raise ValueError("Decision trade history disagrees with replay")
        last = count
        marks.append(mark)
    if reward_mode == "realized":
        return (0.0,) * (len(decisions) - 1) + (profit,)
    boundaries = [0.0, *marks[1:], profit]
    return tuple(b - a for a, b in zip(boundaries, boundaries[1:]))
