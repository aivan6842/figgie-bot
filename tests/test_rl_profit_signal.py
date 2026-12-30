from copy import deepcopy
from unittest import TestCase

import numpy as np

from imitation_learning.strategy_rl.environment import TradingEnvironment
from imitation_learning.strategy_rl.observation import PASS
from imitation_learning.strategy_rl.profit_signal import action_profit_deltas, response_profit_deltas


class ProfitSignalTests(TestCase):
    def test_labels_match_expected_settlement_of_every_legal_trade(self):
        trade_slots = set()
        for seed in range(30):
            env = TradingEnvironment(horizon=6, reward_mode="expected")
            observation = env.reset(seed=seed)
            for _ in range(env.horizon - 1):
                observation, _, _ = env.step(PASS)

            hold = deepcopy(env)
            _, passing_profit, _ = hold.step(PASS)
            deltas = action_profit_deltas(env, observation)
            self.assertEqual(deltas[PASS], 0.0)
            for action, legal in enumerate(observation.legal):
                if legal:
                    trial = deepcopy(env)
                    _, profit, _ = trial.step(action)
                    self.assertAlmostEqual(deltas[action], profit - passing_profit, places=5)
                    if action != PASS:
                        trade_slots.add(action - 1)
                else:
                    self.assertTrue(np.isneginf(deltas[action]))
        self.assertEqual(trade_slots, set(range(8)))

    def test_scoring_preserves_decision_state_and_rng(self):
        env = TradingEnvironment(reward_mode="expected")
        observation = env.reset(seed=8)
        original = deepcopy(env)
        action_profit_deltas(env, observation)
        self.assertEqual(env._rng.getstate(), original._rng.getstate())
        self.assertEqual(env.hands, original.hands)
        self.assertEqual(env.cash, original.cash)
        self.assertEqual(env.step(PASS), original.step(PASS))

    def test_response_labels_match_immediate_labels_at_settlement(self):
        env = TradingEnvironment(horizon=1)
        for seed in range(8):
            observation = env.reset(seed=seed)
            np.testing.assert_allclose(
                response_profit_deltas(env, observation, [4, 9], steps=2),
                action_profit_deltas(env, observation),
                atol=1e-6,
            )

    def test_response_labels_preserve_round_and_are_seeded(self):
        env = TradingEnvironment(horizon=4)
        observation = env.reset(seed=0)
        original = deepcopy(env)
        labels = response_profit_deltas(env, observation, [1, 2], steps=2)
        np.testing.assert_array_equal(labels, response_profit_deltas(env, observation, [1, 2], steps=2))
        np.testing.assert_array_equal(np.isfinite(labels), observation.legal)
        self.assertEqual(env._rng.getstate(), original._rng.getstate())
        self.assertEqual(env.step(PASS), original.step(PASS))
