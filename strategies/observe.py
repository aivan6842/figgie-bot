"""Observation-only strategy: never submit an order. Implement your strategy in simple.py."""
from figgie_bot.models import Action, MarketState


class Strategy:
    def decide(self, state: MarketState) -> list[Action]:
        """Return a list of typed actions, or [] to do nothing.

        Access state.self.cash, state.self.hand.hearts, state.quotes.hearts.offer,
        state.recent_trades, and state.time_remaining_seconds.
        """
        return []
