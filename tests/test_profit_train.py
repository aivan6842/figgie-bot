from unittest import TestCase

import torch

from strategy_rl.profit_train import ProfitPolicy


class ProfitPolicyTests(TestCase):
    def test_untrained_policy_uses_inventory_profit_and_masks_illegal_trades(self):
        policy = ProfitPolicy(input_size=2, action_count=4, profit_scale=10)
        features = torch.zeros((2, 2))
        legal = torch.tensor([[True, False, True, True], [True, True, True, True]])
        priors = torch.tensor([[0.0, 10.0, 1.0, -3.0], [0.0, -1.0, -2.0, -3.0]])

        distribution, _ = policy(features, legal, priors)

        self.assertEqual(distribution.logits.argmax(dim=1).tolist(), [2, 0])
        self.assertEqual(distribution.probs[0, 1].item(), 0.0)
