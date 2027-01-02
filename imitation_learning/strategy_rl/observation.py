"""Public observations shared by the trading sandbox and the live strategy."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from figgie_bot.models.common import Suit

if TYPE_CHECKING:
    from figgie_bot.models.market import MarketState


# Preserve the imitation checkpoint's suit-major order, with bid before ask.
SUITS = ("spades", "hearts", "clubs", "diamonds")
SLOTS = 2 * len(SUITS)
PASS = 0


@dataclass(frozen=True, slots=True)
class Event:
    seat: int
    kind: str
    slot: int
    price: int
    maker: int
    time_ms: int


@dataclass(frozen=True, slots=True)
class Observation:
    seat: int
    hand: tuple[int, ...]
    cash: int
    prices: tuple[int, ...]
    owners: tuple[int, ...]
    last_fill_prices: tuple[int, ...]
    fill_ages_ms: tuple[int, ...]
    time_remaining_seconds: float
    prior_actions: tuple[Event, ...]
    time_ms: int

    @property
    def legal(self) -> tuple[bool, ...]:
        """Pass followed by each executable take in checkpoint slot order."""
        return (True, *(
            0 <= owner < 4 and owner != self.seat and 1 <= price <= 99
            and (self.cash >= price if slot % 2 else self.hand[slot // 2] > 0)
            for slot, (price, owner) in enumerate(zip(self.prices, self.owners))
        ))

    def features(self, configuration):
        from .features import encode

        return encode(self, configuration)

    def for_learner(self) -> Observation:
        """Match the live adapter, which sees transfers but no order history or aggressor."""
        transfers = []
        for event in self.prior_actions:
            if event.kind == "transfer":
                transfers.append(event)
            elif event.kind == "take":
                buyer, seller = (event.seat, event.maker) if event.slot % 2 else (event.maker, event.seat)
                transfers.append(Event(buyer, "transfer", event.slot | 1, event.price, seller, event.time_ms))
        return replace(self, prior_actions=tuple(transfers))


ROUND_SECONDS = 240


def from_market_state(state: MarketState, *, newest_first_trades=None) -> Observation:
    """Adapt a four-seat snapshot using observed trades and current top of book.

    A trade snapshot omits the aggressor. Include those trades as transfers,
    leaving aggressor-dependent features to the encoder's missing-data path.
    """
    if state.self.seat_id >= 4 or any(seat >= 4 for seat in state.player_seats):
        raise ValueError("The RL policy requires seat IDs 0–3")

    trades = state.recent_trades if newest_first_trades is None else newest_first_trades
    prices, owners, fills, ages = [], [], [], []
    remaining = state.time_remaining_seconds
    timestamps = [
        trade.time_remaining_seconds for trade in trades
        if trade.time_remaining_seconds is not None
    ]
    origin = max(ROUND_SECONDS, remaining or 0, *timestamps)
    current_remaining = min(timestamps, default=origin) if remaining is None else remaining
    time_ms = round((origin - current_remaining) * 1000)

    events = []
    for trade in reversed(trades):
        suit = SUITS.index(trade.suit.value)
        timestamp = trade.time_remaining_seconds
        when = time_ms if timestamp is None else min(time_ms, round((origin - timestamp) * 1000))
        if trade.buyer is not None and trade.seller is not None and max(trade.buyer, trade.seller) < 4:
            # The event uses buyer as seat and seller as maker for a transfer.
            events.append(Event(trade.buyer, "transfer", 2 * suit + 1, trade.price, trade.seller, when))
    events.sort(key=lambda event: event.time_ms)

    for name in SUITS:
        market = state.quotes[Suit(name)]
        for quote in (market.bid, market.offer):
            prices.append(-1 if quote is None else quote.price)
            owners.append(-1 if quote is None else quote.seat_id)
        fills.append(-1 if market.last_price is None else market.last_price)
        closest = min(
            (trade.time_remaining_seconds for trade in trades
             if trade.suit.value == name and trade.time_remaining_seconds is not None
             and remaining is not None and trade.time_remaining_seconds >= remaining),
            default=None,
        )
        ages.append(-1 if closest is None else round((closest - remaining) * 1000))

    return Observation(
        seat=state.self.seat_id,
        hand=tuple(state.self.hand[Suit(name)] for name in SUITS),
        cash=state.self.cash,
        prices=tuple(prices),
        owners=tuple(owners),
        last_fill_prices=tuple(fills),
        fill_ages_ms=tuple(ages),
        time_remaining_seconds=-1 if remaining is None else remaining,
        prior_actions=tuple(events),
        time_ms=time_ms,
    )
