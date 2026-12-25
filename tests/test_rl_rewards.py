from unittest import TestCase

from imitation_learning.strategy_rl.environment import REWARD_MODES, TradingEnvironment
from imitation_learning.strategy_rl.evaluate import price_action
from imitation_learning.strategy_rl.train import advance


class RewardTests(TestCase):
    def test_dense_rewards_sum_to_expected_profit(self):
        for horizon in (1, 24):
            for seed in range(10):
                totals = {}
                settled = []
                for mode in REWARD_MODES:
                    env = TradingEnvironment(horizon=horizon, reward_mode=mode)
                    observation = env.reset(seed=seed)
                    total = 0.0
                    for tick in range(horizon):
                        observation, reward, done = env.step(price_action(observation))
                        total += reward
                        self.assertEqual(done, tick == horizon - 1)
                        if not done and mode != "dense":
                            self.assertEqual(reward, 0)
                    totals[mode] = total
                    settled.append(env.realized_profit)
                self.assertEqual(settled, [totals["realized"]] * len(REWARD_MODES))
                self.assertAlmostEqual(totals["dense"], totals["expected"])

    def test_expected_profit_accounts_for_tied_extra_chips(self):
        env = TradingEnvironment()
        env.reset(seed=0)
        # Each suit has square weights (1, 0, 4, 25). Three seats tie
        # for the two leftover chips.
        env.hands = [[1] * 4, [0] * 4, [2] * 4, [5] * 4]
        self.assertAlmostEqual(env._expected_profit(), -50 + 6 + 2 / 3)

    def test_advance_reports_realized_profit_before_reset(self):
        env = TradingEnvironment(horizon=1, reward_mode="expected")
        env.reset(seed=0)
        _, reward, done, profit = advance(env, 0)
        self.assertTrue(done)
        self.assertIsNotNone(profit)
        self.assertIsNone(env.realized_profit)
        self.assertNotEqual(reward, profit)
