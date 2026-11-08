import numpy as np
from scipy.special import comb
from typing import Optional

from figgie_bot.models.actions import Action
from figgie_bot.models.market import MarketState, Hand
from figgie_bot.models.strategy import BaseStrategy
from figgie_bot.models.common import Suit


class Strategy(BaseStrategy):

    def __init__(self, seed: Optional[int] = 42):
        self.seed = seed

    def initialize(self, initial_state: MarketState) -> None:
        """Compute game-specific priors here, using the first observed state.

        New market updates cannot cancel this hook. Decisions begin after its
        instance state is checkpointed, using the latest available market state.
        """
        self.belief_distribution = self.compute_priors(initial_hand=initial_state.self.hand)

    def compute_priors(self, initial_hand: Hand) -> np.ndarray:
        weights = np.array([
            self.hand_likelihood_weight(initial_hand, suit)
            for suit in Suit
        ])

        # The uniform prior and shared likelihood denominator cancel.
        return weights / weights.sum()

    def hand_likelihood_weight(self, initial_hand: Hand, target_suit: Suit) -> float:
        """Return a weight proportional to P(hand | target), not a probability."""
        common_suit = Suit.common_suit(target_suit)

        total = 0
        for suit in Suit:
            if suit == common_suit:
                continue

            # chosen suit is suit with 8 cards
            common_count = initial_hand[common_suit]
            chosen_suit_count = initial_hand[suit]
            count = comb(12, common_count) * comb(8, chosen_suit_count)
            for other_suit in Suit:
                if other_suit == suit or other_suit == common_suit:
                    continue
                count *= comb(10, initial_hand[other_suit])

            total += count
        
        return float(total)

    def decide(self, state: MarketState) -> list[Action]:
        """Return a list of typed actions, or [] to do nothing.

        Access state.self.cash, state.self.hand.hearts, state.quotes.hearts.offer,
        state.recent_trades, and state.time_remaining_seconds.
        """
        print(self.belief_distribution)
        return []
