"""Observation-only strategy: never submit an order. Implement your strategy in simple.py."""
from figgie_bot.models.actions import Action
from figgie_bot.models.market import MarketState
from figgie_bot.models.strategy import BaseStrategy


class Strategy(BaseStrategy):

    def __init__(self):
        self.counter = 1

    def initialize(self, initial_state: MarketState) -> None:
        """Compute game-specific priors here, using the first observed state.

        New market updates cannot cancel this hook. Decisions begin after its
        instance state is checkpointed, using the latest available market state.
        """
        pass

    def decide(self, state: MarketState) -> list[Action]:
        """Return a list of typed actions, or [] to do nothing.

        Access state.self.cash, state.self.hand.hearts, state.quotes.hearts.offer,
        state.recent_trades, and state.time_remaining_seconds.
        """
        self.counter += 1
        print(f"{self.counter=}")
        return []
