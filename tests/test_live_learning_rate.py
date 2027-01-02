"""Check effective Adam learning rates with offline live PPO updates."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase

import torch

from imitation_learning.strategy_rl import live_train
from imitation_learning.strategy_rl.observation import from_market_state
from imitation_learning.strategy_rl.train import learner_inputs, save_checkpoint
from strategies.maker_policy import ACTION_COUNT
from strategies.profit_policy import MakerActorCritic
from tests.test_live_rewards import write_round


class LiveLearningRateTests(IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.root = Path(temporary.name)
        self.source = self.root / "simulator.pt"
        self.destination = self.root / "live.pt"
        self.recording = self.root / "round.jsonl"
        self.states = write_round(self.recording)
        config = SimpleNamespace(
            history=True, detailed_history=True, relative_prices=True, spread_mask=True,
        )
        features, _ = learner_inputs([from_market_state(self.states[0])], config, "cpu", True)
        policy = MakerActorCritic(features.shape[1], ACTION_COUNT)
        simulator_rate = 3e-4
        optimizer = torch.optim.Adam(policy.parameters(), lr=simulator_rate)
        args = SimpleNamespace(
            architecture="mlp", maker=True, device="cpu", horizon=24,
            reward_scale=10.0, learning_rate=simulator_rate,
        )
        save_checkpoint(self.source, policy, optimizer, args, config, 250, 24000, 1000, [])

    async def update(self, number, *options):
        source = ["--pretrained", str(self.source), "--checkpoint", str(self.destination)]
        if number > 1:
            source = ["--resume", str(self.destination)]
        args = live_train.parse_args([
            *source, "--updates", str(number), "--games-per-update", "1",
            "--no-export", "--no-plot-window", *options,
        ])

        async def play_round(_args, decide):
            for state in self.states:
                decide(state)
            return self.recording

        await live_train.train(args, play_round)
        checkpoint = torch.load(self.destination, map_location="cpu", weights_only=True)
        self.assertTrue(checkpoint["optimizer"]["state"])
        return checkpoint["optimizer"]["param_groups"][0]["lr"]

    async def test_new_live_run_uses_new_default(self):
        self.assertEqual(await self.update(1), 5e-5)

    async def test_resume_keeps_saved_rate_until_explicit_override(self):
        self.assertEqual(await self.update(1, "--learning-rate", "1e-5"), 1e-5)
        self.assertEqual(await self.update(2), 1e-5)
        self.assertEqual(await self.update(3, "--learning-rate", "5e-5"), 5e-5)
        self.assertEqual(await self.update(4), 5e-5)
