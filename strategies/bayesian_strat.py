"""Observation-only strategy: never submit an order. Implement your strategy in simple.py."""
from figgie_bot.models.actions import Action
from figgie_bot.models.market import MarketState, Hand
from figgie_bot.models.strategy import BaseStrategy


class Strategy(BaseStrategy):

    def __init__(self):
        pass

    def initialize(self, initial_state: MarketState) -> None:
        """Compute game-specific priors here, using the first observed state.

        New market updates cannot cancel this hook. Decisions begin after its
        instance state is checkpointed, using the latest available market state.
        """
        self.priors = self.compute_priors(initial_hand=initial_state.self.hand)

    def compute_priors(self, initial_hand: Hand) -> int:
        return 0

    def decide(self, state: MarketState) -> list[Action]:
        """Return a list of typed actions, or [] to do nothing.

        Access state.self.cash, state.self.hand.hearts, state.quotes.hearts.offer,
        state.recent_trades, and state.time_remaining_seconds.
        """
        return []
