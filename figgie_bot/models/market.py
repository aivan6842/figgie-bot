"""Immutable player, quote, trade, and market state models."""
from __future__ import annotations

from typing import Annotated

from pydantic import Field

from .common import Model, Price, RemainingTime, SeatId, Suit, SuitMap


class PlayerState(Model):
    seat_id: SeatId
    cash: Annotated[int, Field(ge=0, le=1_000_000_000)]
    hand: SuitMap[Annotated[int, Field(ge=0, le=40)]]


class Quote(Model):
    seat_id: SeatId
    price: Price


class Market(Model):
    bid: Quote | None
    offer: Quote | None
    last_price: Price | None


class Trade(Model):
    suit: Annotated[Suit, Field(strict=False)]
    price: Price
    buyer: SeatId | None
    seller: SeatId | None
    time_remaining_seconds: RemainingTime | None


class MarketState(Model):
    schema_version: Annotated[int, Field(ge=1, le=1)]
    self: PlayerState
    quotes: SuitMap[Market]
    recent_trades: Annotated[tuple[Trade, ...], Field(max_length=30, strict=False)]
    time_remaining_seconds: RemainingTime | None

    @classmethod
    def from_wire(cls, value: object) -> MarketState:
        """Validate browser JSON, including nested models and camelCase aliases."""
        return cls.model_validate(value)
