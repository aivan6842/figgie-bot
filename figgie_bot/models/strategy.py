"""Interface implemented by per-game strategy instances."""
from typing import Protocol

from .actions import Action
from .market import MarketState


class Strategy(Protocol):
    def decide(self, state: MarketState) -> list[Action]: ...


