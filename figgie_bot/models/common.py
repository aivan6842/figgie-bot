"""Shared suit, order side, and immutable suit map types."""
from enum import Enum
from typing import Annotated, Generic, Iterator, TypeVar

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class Suit(str, Enum):
    SPADES = 'spades'
    CLUBS = 'clubs'
    DIAMONDS = 'diamonds'
    HEARTS = 'hearts'

    @classmethod
    def common_suit(cls, target_suit: "Suit") -> "Suit":
        """Returns the common suit given target suit"""
        if target_suit == cls.SPADES: return cls.CLUBS
        if target_suit == cls.CLUBS: return cls.SPADES
        if target_suit == cls.DIAMONDS: return cls.HEARTS
        return cls.DIAMONDS 


class Side(str, Enum):
    BID = 'bid'
    OFFER = 'offer'


class Model(BaseModel):
    """Immutable models with strict values and browser-compatible field aliases."""
    model_config = ConfigDict(
        frozen=True, strict=True, alias_generator=to_camel,
        populate_by_name=True, revalidate_instances='always',
    )


Price = Annotated[int, Field(ge=1, le=99)]
SeatId = Annotated[int, Field(ge=0, le=4)]
RemainingTime = Annotated[float, Field(ge=0, le=1_000_000, allow_inf_nan=False)]

T = TypeVar('T')


class SuitMap(Model, Generic[T]):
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


