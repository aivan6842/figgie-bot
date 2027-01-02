from unittest import TestCase

from imitation_learning.strategy_rl.environment import ANTE, REWARD_MODES, STARTING_CASH, Order, TradingEnvironment
from imitation_learning.strategy_rl.evaluate import price_action
from imitation_learning.strategy_rl.observation import SLOTS, SUITS
from imitation_learning.strategy_rl.train import advance, step_action
from strategies.maker_policy import QUOTE_START, quote_prices


class RewardTests(TestCase):
    def test_dense_rewards_sum_to_realized_profit(self):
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
                self.assertAlmostEqual(totals["dense"], totals["realized"])

    def test_deals_and_hidden_goal(self):
        env = TradingEnvironment(opponent=lambda *_: None)
        partners = {"spades": "clubs", "clubs": "spades", "hearts": "diamonds", "diamonds": "hearts"}
        seen = set()
        for seed in range(120):
            obs = env.reset(seed)
            self.assertEqual(obs.time_remaining_seconds + obs.time_ms / 1000, 240)
            self.assertEqual(env.cash, [300] * 4)
            self.assertEqual(list(map(sum, env.hands)), [10] * 4)
            counts = tuple(map(sum, zip(*env.hands)))
            seen.add(counts)
            self.assertEqual(sorted(counts), [8, 10, 10, 12])
            self.assertEqual(SUITS[env._target_asset], partners[SUITS[counts.index(12)]])
            # Changing only the simulator's private goal must leave policy inputs unchanged.
            env._target_asset = (env._target_asset + 1) % 4
            self.assertEqual(env._observe(0), obs)
        self.assertEqual(len(seen), 12)

    def test_goal_card_payout_and_majority_bonus(self):
        for holdings, payouts in (
            ([3, 1, 2, 2], [150, 10, 20, 20]),
            ([4, 4, 2, 0], [90, 90, 20, 0]),
            ([2, 2, 2, 2], [50, 50, 50, 50]),
            ([1, 0, 2, 7], [10, 0, 20, 170]),
        ):
            env = TradingEnvironment(opponent=lambda *_: None, horizon=1)
            env.reset(seed=0)
            for hand, count in zip(env.hands, holdings):
                hand[env._target_asset] = count
            self.assertEqual(env._expected_profit(), payouts[0] - ANTE)
            _, reward, _ = env.step(0)
            self.assertEqual(reward, payouts[0] - ANTE)
            self.assertEqual(env.cash, [300 + payout for payout in payouts])

    def test_expected_profit_accounts_for_tied_extra_chips(self):
        env = TradingEnvironment(opponent=lambda *_: None, horizon=2, reward_mode="dense")
        env.reset(seed=0)
        for hand, count in zip(env.hands, [3, 3, 3, 1]):
            hand[env._target_asset] = count
        self.assertAlmostEqual(env._expected_profit(), -50 + 30 + 100 / 3)
        _, first, _ = env.step(0)
        _, last, _ = env.step(0)
        self.assertAlmostEqual(first + last, env.realized_profit)
        self.assertEqual(sorted(env.cash), [310, 363, 363, 364])

    def test_trade_clears_all_quotes_and_preserves_fill_history(self):
        env = TradingEnvironment(opponent=lambda *_: None)
        obs = env.reset(seed=3)
        asset = next(i for i, count in enumerate(obs.hand) if count)
        env._quote(1, 2 * asset, 6)
        env._quote(2, (2 * asset + 2) % SLOTS, 4)
        self.assertEqual(sum(owner >= 0 for owner in env._observe(0).owners), 2)
        after, _, _ = env.step(2 * asset + 1)
        self.assertEqual(after.owners, (-1,) * SLOTS)
        self.assertEqual(after.prices, (-1,) * SLOTS)
        self.assertEqual(after.last_fill_prices[asset], 6)
        self.assertEqual(after.hand[asset], obs.hand[asset] - 1)
        self.assertEqual(after.cash, obs.cash + 6)
        self.assertEqual(sum(env.cash), 1200)
        self.assertEqual(sum(map(sum, env.hands)), 40)

    def test_advance_reports_realized_profit_before_reset(self):
        env = TradingEnvironment(horizon=1, reward_mode="expected")
        env.reset(seed=0)
        _, reward, done, profit = advance(env, 0)
        self.assertTrue(done)
        self.assertIsNotNone(profit)
        self.assertIsNone(env.realized_profit)
        self.assertEqual(reward, profit)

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
