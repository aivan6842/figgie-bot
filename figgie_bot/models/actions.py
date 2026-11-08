"""Typed trading actions and their value constraints."""
from typing import Literal, TypeAlias

from .common import Model, Price, Side, Suit


class QuoteAction(Model):
    suit: Suit
    side: Side
    price: Price
    kind: Literal['quote'] = 'quote'


class CancelAction(Model):
    suit: Suit
    side: Side
    kind: Literal['cancel'] = 'cancel'


class TakeAction(Model):
    suit: Suit
    side: Side
    price: Price
    kind: Literal['take'] = 'take'


Action: TypeAlias = QuoteAction | CancelAction | TakeAction
