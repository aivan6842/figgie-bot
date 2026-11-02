"""Typed strategy API and conversion at the browser/worker JSON boundary."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import ClassVar, Generic, Iterator, Literal, Protocol, TypeAlias, TypeVar, cast


class Suit(str, Enum):
    SPADES = 'spades'
    CLUBS = 'clubs'
    DIAMONDS = 'diamonds'
    HEARTS = 'hearts'


class Side(str, Enum):
    BID = 'bid'
    OFFER = 'offer'


T = TypeVar('T')


@dataclass(frozen=True, slots=True)
class SuitMap(Generic[T]):
    spades: T
    clubs: T
    diamonds: T
    hearts: T

    def __getitem__(self, suit: Suit) -> T:
        if suit is Suit.SPADES:
            return self.spades
        if suit is Suit.CLUBS:
            return self.clubs
        if suit is Suit.DIAMONDS:
            return self.diamonds
        if suit is Suit.HEARTS:
            return self.hearts
        raise KeyError(suit)

    def items(self) -> Iterator[tuple[Suit, T]]:
        for suit in Suit:
            yield suit, self[suit]


@dataclass(frozen=True, slots=True)
class PlayerState:
    seat_id: int
    cash: int
    hand: SuitMap[int]


@dataclass(frozen=True, slots=True)
class Quote:
    seat_id: int
    price: int


@dataclass(frozen=True, slots=True)
class Market:
    bid: Quote | None
    offer: Quote | None
    last_price: int | None


@dataclass(frozen=True, slots=True)
class Trade:
    suit: Suit
    price: int
    buyer: int | None
    seller: int | None
    time_remaining_seconds: float | None


@dataclass(frozen=True, slots=True)
class MarketState:
    schema_version: int
    self: PlayerState
    quotes: SuitMap[Market]
    recent_trades: tuple[Trade, ...]
    time_remaining_seconds: float | None

    @classmethod
    def from_wire(cls, value: object) -> MarketState:
        """Validate incoming JSON and create a fully typed, immutable state."""
        data = _object(value)
        if _integer(_field(data, 'schemaVersion'), 0, 1_000_000) != 1:
            raise ValueError('Unsupported market state schema')
        player = _object(_field(data, 'self'))
        hand = _object(_field(player, 'hand'))
        quotes = _object(_field(data, 'quotes'))
        trades = _field(data, 'recentTrades')
        if not isinstance(trades, list) or len(trades) > 30:
            raise ValueError('recentTrades must be a list of at most 30 trades')
        return cls(
            schema_version=1,
            self=PlayerState(
                seat_id=_integer(_field(player, 'seatId'), 0, 4),
                cash=_integer(_field(player, 'cash'), 0, 1_000_000_000),
                hand=SuitMap(*(_integer(_field(hand, suit.value), 0, 40) for suit in Suit)),
            ),
            quotes=SuitMap(*(_market(_field(quotes, suit.value)) for suit in Suit)),
            recent_trades=tuple(_trade(trade) for trade in trades),
            time_remaining_seconds=_time(_field(data, 'timeRemainingSeconds')),
        )


def _action_fields(suit: Suit, side: Side) -> None:
    if not isinstance(suit, Suit) or not isinstance(side, Side):
        raise TypeError('Actions require Suit and Side enum values')


@dataclass(frozen=True, slots=True)
class QuoteAction:
    suit: Suit
    side: Side
    price: int
    kind: ClassVar[Literal['quote']] = 'quote'

    def __post_init__(self) -> None:
        _action_fields(self.suit, self.side)
        _integer(self.price, 1, 99)


@dataclass(frozen=True, slots=True)
class CancelAction:
    suit: Suit
    side: Side
    kind: ClassVar[Literal['cancel']] = 'cancel'

    def __post_init__(self) -> None:
        _action_fields(self.suit, self.side)


@dataclass(frozen=True, slots=True)
class TakeAction:
    suit: Suit
    side: Side
    price: int
    kind: ClassVar[Literal['take']] = 'take'

    def __post_init__(self) -> None:
        _action_fields(self.suit, self.side)
        _integer(self.price, 1, 99)


Action: TypeAlias = QuoteAction | CancelAction | TakeAction


class Strategy(Protocol):
    def __call__(self, state: MarketState) -> list[Action]: ...


def action_to_wire(value: object) -> dict[str, object]:
    """Serialize one typed action."""
    if not isinstance(value, (QuoteAction, CancelAction, TakeAction)):
        raise TypeError('Each action must be a QuoteAction, CancelAction, or TakeAction')
    value.__post_init__()
    item: dict[str, object] = {'kind': value.kind, 'suit': value.suit.value, 'side': value.side.value}
    if isinstance(value, (QuoteAction, TakeAction)):
        item['price'] = value.price
    return item


def actions_to_wire(value: object) -> list[dict[str, object]]:
    """Validate and serialize the strategy's complete action list."""
    if not isinstance(value, list) or len(value) > 64:
        raise TypeError('decide(state) must return a list of at most 64 typed actions; use [] for no action')
    return [action_to_wire(action) for action in value]


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError('Expected a JSON object with string keys')
    return cast(dict[str, object], value)


def _field(data: dict[str, object], name: str) -> object:
    if name not in data:
        raise ValueError(f'Missing market state field: {name}')
    return data[name]


def _integer(value: object, low: int, high: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f'Expected integer from {low} to {high}, got {value!r}')
    return value


def _time(value: object) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1_000_000:
        raise ValueError('Invalid remaining time')
    return float(value)


def _optional_seat(value: object) -> int | None:
    return None if value is None else _integer(value, 0, 4)


def _quote(value: object) -> Quote | None:
    if value is None:
        return None
    data = _object(value)
    return Quote(_integer(_field(data, 'seatId'), 0, 4), _integer(_field(data, 'price'), 1, 99))


def _market(value: object) -> Market:
    data = _object(value)
    last_price = _field(data, 'lastPrice')
    return Market(_quote(_field(data, 'bid')), _quote(_field(data, 'offer')),
                  None if last_price is None else _integer(last_price, 1, 99))


def _trade(value: object) -> Trade:
    data = _object(value)
    suit = _field(data, 'suit')
    if not isinstance(suit, str):
        raise ValueError('Invalid trade suit')
    return Trade(Suit(suit), _integer(_field(data, 'price'), 1, 99),
                 _optional_seat(_field(data, 'buyer')), _optional_seat(_field(data, 'seller')),
                 _time(_field(data, 'timeRemainingSeconds')))
