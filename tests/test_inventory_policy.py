from dataclasses import replace
from unittest import TestCase

from strategies.inventory_policy import inventory_action
from imitation_learning.strategy_rl.observation import PASS, Observation


class InventoryPolicyTests(TestCase):
    def test_selects_positive_edge_and_respects_legal_mask(self):
        observation = Observation(
            seat=0,
            hand=(2, 2, 2, 2),
            cash=300,
            prices=(99, -1, -1, -1, -1, -1, -1, -1),
            owners=(1, -1, -1, -1, -1, -1, -1, -1),
            last_fill_prices=(-1,) * 4,
            fill_ages_ms=(-1,) * 4,
            time_remaining_seconds=180,
            prior_actions=(),
            time_ms=0,
        )
        self.assertEqual(inventory_action(observation), 1)
        self.assertEqual(inventory_action(replace(observation, hand=(0, 3, 3, 2))), PASS)
        ask = replace(observation, prices=(-1, 99, *observation.prices[2:]),
                      owners=(-1, 1, *observation.owners[2:]))
        self.assertEqual(inventory_action(ask), PASS)
        self.assertEqual(inventory_action(replace(ask, prices=(-1, 1, *ask.prices[2:]))), 2)
