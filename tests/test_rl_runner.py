from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import torch

from imitation_learning.strategy_rl.environment import TradingEnvironment
from imitation_learning.strategy_rl.evaluate import score_round
from imitation_learning.strategy_rl.train import check_ruleset, learner_inputs, save_checkpoint, validate_maker
from strategies.inventory_policy import goal_probabilities
from strategies.maker_policy import ACTION_COUNT, maker_inputs
from strategies.profit_policy import MakerActorCritic


class RunnerTests(TestCase):
    def setUp(self):
        self.config = SimpleNamespace(history=True, detailed_history=True, relative_prices=True, spread_mask=True)
        self.env = TradingEnvironment(horizon=4, reward_mode="dense")
        self.observation = self.env.reset(seed=42)
        self.features, self.legal = learner_inputs([self.observation], self.config, "cpu", maker=True)
        self.policy = MakerActorCritic(self.features.shape[1], ACTION_COUNT)

    def test_maker_inputs_match_live_features_and_keep_prior_at_end(self):
        live = self.observation.for_learner()
        local, shared, _ = live.features(self.config)
        offset = local.size + shared.size
        torch.testing.assert_close(self.features[0, offset:offset + 4], torch.tensor(goal_probabilities(live)))
        features, legal = learner_inputs([live], self.config, "cpu", maker=True)
        torch.testing.assert_close(self.features, features)
        torch.testing.assert_close(self.legal, legal)
        prior = features[0, -ACTION_COUNT:]
        self.assertEqual(prior.sum().item(), 1)
        self.assertEqual(prior.argmax().item(), maker_inputs(live)[1])

    def test_checkpoint_marks_new_rules_and_rejects_legacy(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            save_checkpoint(path, self.policy, torch.optim.Adam(self.policy.parameters()),
                            SimpleNamespace(device="cpu"), self.config, 1, 4, 1, [0.0])
            checkpoint = torch.load(path, weights_only=True)
            check_ruleset(checkpoint)
            del checkpoint["ruleset"]
            with self.assertRaisesRegex(ValueError, "40-card"):
                check_ruleset(checkpoint)

    def test_greedy_untrained_maker_matches_paired_baseline(self):
        args = SimpleNamespace(validation_seed=30, validation_rounds=4, horizon=4)
        with ThreadPoolExecutor(max_workers=2) as pool:
            result = validate_maker(self.policy, self.env.opponent, self.config, "cpu", pool, args)
        self.assertEqual(result["validation_realized_gain"], 0.0)
        self.assertEqual(result["validation_realized_gain_ci95"], [0.0, 0.0])

    def test_score_round_accumulates_dense_reward(self):
        profit, total, _ = score_round(self.env, 42, lambda obs: maker_inputs(obs)[1])
        self.assertAlmostEqual(profit, total)

    def test_prior_schedule_and_transformer_checkpoint(self):
        from imitation_learning.strategy_rl.train import maker_strength
        from strategies.profit_policy import checkpoint_maker

        self.assertEqual([maker_strength(i, 5, 0, 3) for i in range(1, 5)], [5, 2.5, 0, 0])
        self.assertEqual(maker_strength(50, 5, 0, 0), 5)
        features, legal = learner_inputs([self.observation], self.config, "cpu", True, "transformer")
        policy = MakerActorCritic(features.shape[1], ACTION_COUNT, "transformer", 2.5)
        checkpoint = dict(args=dict(architecture="transformer"), policy=policy.state_dict(), prior_strength=2.5)
        restored = checkpoint_maker(checkpoint, ACTION_COUNT)
        with torch.inference_mode():
            dist, value = restored(features, legal)
            expected, target = policy(features, legal)
        self.assertTrue(torch.isfinite(value).all())
        torch.testing.assert_close(value, target)
        torch.testing.assert_close(dist.probs, expected.probs)
        self.assertEqual(restored.prior_strength, 2.5)
        legacy = checkpoint_maker(dict(args={}, policy=self.policy.state_dict()), ACTION_COUNT)
        self.assertEqual(legacy.prior_strength, 5)
