"""A seeded four-seat trading sandbox with a hidden target and pooled payout."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import dataclass
from random import Random

from .observation import Event, Observation, PASS, ROUND_SECONDS, SLOTS, SUITS


SEATS = 4
STARTING_CASH = 350
ANTE = 50
UNITS_PER_ASSET = 8


@dataclass(frozen=True, slots=True)
class Order:
    kind: str
    slot: int
    price: int | None = None


@dataclass(frozen=True, slots=True)
class Quote:
    seat: int
    price: int


Opponent = Callable[[Observation, Random], Order | None]


def baseline_opponent(observation: Observation, rng: Random) -> Order | None:
    """Provide deterministic-seed liquidity and take favorable prices."""
    takes = []
    for slot, can_take in enumerate(observation.legal[1:]):
        if can_take:
            price = observation.prices[slot]
            if (slot % 2 and price <= 7) or (slot % 2 == 0 and price >= 9):
                takes.append(slot)
    if takes and rng.random() < 0.5:
        return Order("take", rng.choice(takes))
    quotes = list(range(0, SLOTS, 2)) if observation.cash > 0 else []
    quotes.extend(slot for slot in range(1, SLOTS, 2) if observation.hand[slot // 2] > 0)
    return Order("quote", rng.choice(quotes)) if quotes else None


REWARD_MODES = ("realized", "expected", "dense")


def pool_shares(holdings: Sequence[int]) -> list[tuple[int, int]]:
    weights = [count ** 2 for count in holdings]
    total_weight = sum(weights)
    return [divmod(SEATS * ANTE * weight, total_weight) for weight in weights]


def expected_seat_payout(holdings: Sequence[int], seat: int) -> float:
    shares = pool_shares(holdings)
    whole, remainder = shares[seat]
    spare = SEATS * ANTE - sum(chips for chips, _ in shares)
    ahead = sum(other > remainder for _, other in shares)
    tied = sum(other == remainder for _, other in shares)
    # A uniform tie break shares the remaining extra chips in expectation.
    return whole + min(1.0, max(0.0, (spare - ahead) / tied))


class TradingEnvironment:
    """Seats 1–3 act in order before every pass-or-take decision by seat 0.

    Each seat pays an ante. A uniformly chosen target stays hidden during
    trading. At settlement each seat's pool share is proportional to the square
    of its final target holdings. Only cash counts toward terminal profit.
    """

    def __init__(
        self, opponent: Opponent | None = None, *, horizon: int = 24,
        reward_mode: str = "realized",
    ):
        if horizon < 1:
            raise ValueError("The horizon must be positive")
        self.opponent = baseline_opponent if opponent is None else opponent
        self.horizon = horizon
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"Unknown reward mode: {reward_mode}")
        self.reward_mode = reward_mode
        self.realized_profit: float | None = None
        self._rng = Random()
        self._done = True

    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self._rng.seed(seed)
        assets = [asset for asset in range(len(SUITS)) for _ in range(UNITS_PER_ASSET)]
        self._rng.shuffle(assets)
        self.hands = [[0] * len(SUITS) for _ in range(SEATS)]
        for index, asset in enumerate(assets):
            self.hands[index % SEATS][asset] += 1
        self.cash = [STARTING_CASH - ANTE] * SEATS
        self._target_asset = self._rng.randrange(len(SUITS))
        self._book: list[Quote | None] = [None] * SLOTS
        self._last_fills: list[Event | None] = [None] * len(SUITS)
        self._events: list[Event] = []
        self._tick = 0
        self._turn = 0
        self._done = False
        self.realized_profit = None
        self._previous_mark = 0.0
        self._play_opponents()
        return self._observe(0)

    def step(self, action: int) -> tuple[Observation, float, bool]:
        if self._done:
            raise RuntimeError("Reset before requesting another decision")
        if not 0 <= action <= SLOTS or not self._observe(0).legal[action]:
            raise ValueError(f"Illegal learner action {action}")
        if action != PASS:
            self._take(0, action - 1)
        self._tick += 1
        self._turn += 1
        self._done = self._tick == self.horizon
        if self._done:
            expected = self._expected_profit() if self.reward_mode != "realized" else 0.0
            self._pay_pool()
            self.realized_profit = float(self.cash[0] - STARTING_CASH)
            reward = self.realized_profit if self.reward_mode == "realized" else expected - self._previous_mark
            return self._observe(0), reward, True
        self._play_opponents()
        reward = 0.0
        if self.reward_mode == "dense":
            mark = self._expected_profit()
            reward = mark - self._previous_mark
            self._previous_mark = mark
        return self._observe(0), reward, False

    def fork_for_rollout(self, seed: int) -> TradingEnvironment:
        """Copy the current round for a counterfactual with independent randomness."""
        branch = copy(self)
        branch.hands = [hand.copy() for hand in self.hands]
        branch.cash = self.cash.copy()
        branch._book = self._book.copy()
        branch._last_fills = self._last_fills.copy()
        branch._events = self._events.copy()
        branch._rng = Random(seed)
        branch.reward_mode = "expected"
        return branch

    def _expected_profit(self) -> float:
        payout = sum(
            expected_seat_payout([hand[asset] for hand in self.hands], 0)
            for asset in range(len(SUITS))
        )
        return self.cash[0] - STARTING_CASH + payout / len(SUITS)

    def _pay_pool(self) -> None:
        pool = SEATS * ANTE
        shares = pool_shares([hand[self._target_asset] for hand in self.hands])
        for seat, (payout, _) in enumerate(shares):
            self.cash[seat] += payout

        # Resolve equal remainders with seeded randomness rather than seat priority.
        seats = list(range(SEATS))
        self._rng.shuffle(seats)
        seats.sort(key=lambda seat: shares[seat][1], reverse=True)
        remaining = pool - sum(payout for payout, _ in shares)
        for seat in seats[:remaining]:
            self.cash[seat] += 1

    def _time_ms(self) -> int:
        return round(ROUND_SECONDS * 1000 * self._turn / (self.horizon * SEATS))

    def _observe(self, seat: int) -> Observation:
        current_ms = self._time_ms()
        return Observation(
            seat=seat,
            hand=tuple(self.hands[seat]),
            cash=self.cash[seat],
            prices=tuple(-1 if quote is None else quote.price for quote in self._book),
            owners=tuple(-1 if quote is None else quote.seat for quote in self._book),
            last_fill_prices=tuple(-1 if fill is None else fill.price for fill in self._last_fills),
            fill_ages_ms=tuple(-1 if fill is None else current_ms - fill.time_ms for fill in self._last_fills),
            time_remaining_seconds=(ROUND_SECONDS * 1000 - current_ms) / 1000,
            prior_actions=tuple(self._events),
            time_ms=current_ms,
        )

    def _play_opponents(self) -> None:
        for seat in range(1, SEATS):
            observation = self._observe(seat)
            order = self.opponent(observation, self._rng)
            if order is not None and 0 <= order.slot < SLOTS:
                if order.kind == "quote":
                    self._quote(seat, order.slot, order.price)
                elif order.kind == "take" and observation.legal[order.slot + 1]:
                    self._take(seat, order.slot)
            self._turn += 1

    def _quote(self, seat: int, slot: int, price: int | None) -> None:
        is_ask = slot % 2 == 1
        asset = slot // 2
        best = self._book[slot]
        opposite = self._book[slot ^ 1]
        if price is None:
            if best is not None:
                price = best.price - 1 if is_ask else best.price + 1
            else:
                fill = self._last_fills[asset]
                reference = 8 if fill is None else fill.price
                price = min(99, reference + 2) if is_ask else max(1, reference - 2)
                if opposite is not None:
                    price = max(price, opposite.price + 1) if is_ask else min(price, opposite.price - 1)
        if not 1 <= price <= 99:
            return
        if is_ask:
            if self.hands[seat][asset] < 1:
                return
            if (best is not None and price >= best.price) or (opposite is not None and price <= opposite.price):
                return
        else:
            reserved = sum(
                quote.price for index, quote in enumerate(self._book)
                if index != slot and index % 2 == 0 and quote is not None and quote.seat == seat
            )
            if price > self.cash[seat] - reserved:
                return
            if (best is not None and price <= best.price) or (opposite is not None and price >= opposite.price):
                return
        self._book[slot] = Quote(seat, price)
        self._events.append(Event(seat, "quote", slot, price, -1, self._time_ms()))

    def _take(self, seat: int, slot: int) -> None:
        quote = self._book[slot]
        assert quote is not None
        asset = slot // 2
        buyer, seller = (seat, quote.seat) if slot % 2 else (quote.seat, seat)
        self.cash[buyer] -= quote.price
        self.cash[seller] += quote.price
        self.hands[buyer][asset] += 1
        self.hands[seller][asset] -= 1
        self._book[slot] = None
        self._remove_unfunded_quotes(buyer, seller, asset)
        fill = Event(seat, "take", slot, quote.price, quote.seat, self._time_ms())
        self._events.append(fill)
        self._last_fills[asset] = fill

    def _remove_unfunded_quotes(self, buyer: int, seller: int, asset: int) -> None:
        ask_slot = 2 * asset + 1
        ask = self._book[ask_slot]
        if ask is not None and ask.seat == seller and self.hands[seller][asset] == 0:
            self._book[ask_slot] = None

        # An aggressive buy can use reserved cash. Cancel bids that the buyer
        # can no longer fund, retaining earlier slots in checkpoint order.
        available = self.cash[buyer]
        for slot in range(0, SLOTS, 2):
            bid = self._book[slot]
            if bid is not None and bid.seat == buyer:
                if bid.price > available:
                    self._book[slot] = None
                else:
                    available -= bid.price
