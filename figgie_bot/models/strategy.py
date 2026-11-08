"""Base class for per-game strategies."""
from abc import ABC, abstractmethod

from .actions import Action
from .market import MarketState


class BaseStrategy(ABC):
    @abstractmethod
    def initialize(self, initial_state: MarketState) -> None:
        """Compute per-game state before cancellable decisions begin."""
        raise NotImplementedError

    @abstractmethod
    def decide(self, state: MarketState) -> list[Action]:
        """Return typed actions for the current market snapshot."""
        raise NotImplementedError
