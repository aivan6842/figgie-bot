from unittest import TestCase

from imitation_learning.strategy_rl.environment import ANTE, REWARD_MODES, STARTING_CASH, Order, TradingEnvironment
from imitation_learning.strategy_rl.evaluate import price_action
from imitation_learning.strategy_rl.train import advance, step_action
from strategies.maker_policy import QUOTE_START, quote_prices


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

    def test_passive_fill_changes_cash_inventory_and_round_reward(self):
        def take_learner_bid(observation, _):
            if observation.owners[0] == 0 and observation.legal[1]:
                return Order("take", 0)
            return None

        env = TradingEnvironment(take_learner_bid, horizon=2, reward_mode="dense")
        initial = env.reset(seed=0)
        bid = quote_prices(initial)[0]
        after, reward, done = step_action(env, initial, QUOTE_START)
        self.assertFalse(done)
        self.assertEqual(after.cash, STARTING_CASH - ANTE - bid)
        self.assertEqual(after.hand[0], initial.hand[0] + 1)
        self.assertEqual(after.prior_actions[-1].maker, 0)
        expected = env._expected_profit()
        _, terminal_reward, done = step_action(env, after, 0)
        self.assertTrue(done)
        self.assertAlmostEqual(reward + terminal_reward, expected)
