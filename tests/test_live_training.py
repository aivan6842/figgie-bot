"""Live PPO with a local browser double. These tests never connect to Figgie."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import torch

from imitation_learning.strategy_rl import live_train
from imitation_learning.strategy_rl.observation import from_market_state
from imitation_learning.strategy_rl.train import learner_inputs, save_checkpoint
from strategies.maker_policy import ACTION_COUNT
from strategies.profit_policy import MakerActorCritic, checkpoint_maker
from tests.test_live_rewards import write_round


class LiveTrainingTests(IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "simulated.pt"
        self.destination = self.root / "live.pt"
        self.config = SimpleNamespace(
            history=True, detailed_history=True, relative_prices=True, spread_mask=True,
        )
        initial = write_round(self.root / "initial.jsonl")[0]
        features, _ = learner_inputs(
            [from_market_state(initial)], self.config, "cpu", True, "transformer",
        )
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.policy = MakerActorCritic(features.shape[1], ACTION_COUNT, "transformer", 1.25)
        self.policy.eval()
        self.args = self.options()
        self.args.retry_delay = 0
        self.args.retries = 1

    def options(self, *, resume=False):
        source = ["--resume", str(self.destination)] if resume else [
            "--pretrained", str(self.source), "--checkpoint", str(self.destination),
        ]
        return live_train.parse_args([
            *source, "--updates", "2" if resume else "1", "--device", "cpu",
            "--data-dir", str(self.root / "data"),
            "--workers", "2", "--games-per-update", "2", "--no-plot-window",
        ])

    async def collect(self, browser):
        return await live_train.collect_batch(self.args, self.policy, self.config, browser)

    def record(self, name, decide, *, incomplete=False):
        path = self.root / f"{name}.jsonl"
        states = write_round(path, match_id=name)
        for state in states:
            decide(state)
        if incomplete:
            path.write_text("".join(line for line in path.read_text().splitlines(True)
                                    if "onRoundEnded" not in line))
        return path

    async def test_missing_reveal_dropped_and_other_worker_preserved(self):
        calls = []

        async def browser(args, decide):
            index = len(calls)
            calls.append(index)
            await asyncio.sleep(0)
            return self.record(f"Match{index}", decide, incomplete=index == 0)

        episodes = await self.collect(browser)
        self.assertEqual(len(episodes), 2)
        self.assertEqual({episode.path.name for episode in episodes}, {"Match1.jsonl", "Match2.jsonl"})
        exported = set(self.args.data_dir.glob("*.jsonl"))
        self.assertEqual(len(exported), 2)
        self.assertEqual(exported, {e.exported for e in episodes})
        for episode in episodes:
            self.assertEqual(episode.exported.read_bytes(), episode.path.read_bytes())
            self.assertEqual(len(episode.actions), 3)
            self.assertAlmostEqual(episode.rewards.sum().item(), -27)
            self.assertTrue(episode.legal.gather(1, episode.actions[:, None]).all())

    async def test_export_failure_keeps_verified_game_and_archive(self):
        self.args.workers = self.args.games_per_update = 1
        async def browser(args, decide):
            return self.record("MatchBackup", decide)

        with patch.object(live_train, "export_verified", side_effect=OSError("full")) as export:
            episode, = await self.collect(browser)
            export.assert_called_once()
        self.assertIsNone(episode.exported)
        self.assertTrue(episode.path.exists())

    async def test_no_export_keeps_only_local_archive(self):
        self.args.workers = self.args.games_per_update = 1
        self.args.export = False
        async def browser(args, decide):
            return self.record("MatchPrivate", decide)

        episode, = await self.collect(browser)
        self.assertTrue(episode.path.exists())
        self.assertFalse(self.args.data_dir.exists())

    async def test_timeout_cancels_stuck_browser_then_retries(self):
        self.args.workers = self.args.games_per_update = 1
        self.args.game_timeout = 0.2
        cancelled = asyncio.Event()

        async def browser(args, decide):
            if not cancelled.is_set():
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return self.record("MatchRecovered", decide)

        episodes = await asyncio.wait_for(self.collect(browser), timeout=3)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(len(episodes), 1)

    async def test_retry_limit_preserves_partial_batch(self):
        self.args.retries = 0
        calls = []

        async def browser(args, decide):
            calls.append(True)
            if len(calls) == 1:
                raise ConnectionError("Chromium disconnected")
            return self.record("MatchKept", decide)

        episodes = await self.collect(browser)
        self.assertEqual([episode.path.name for episode in episodes], ["MatchKept.jsonl"])

    async def test_stale_submission_discarded_before_scoring(self):
        self.args.workers = self.args.games_per_update = 1

        async def browser(args, decide):
            path = self.root / "stale.jsonl"
            initial, stale, final = write_round(path)
            decide(initial)
            decide(stale)
            decide.discard()
            decide(final)
            return path

        episode, = await self.collect(browser)
        self.assertEqual(len(episode.actions), 2)
        self.assertAlmostEqual(episode.rewards.sum().item(), -27)

    async def test_variable_length_games_have_independent_terminal_returns(self):
        lengths = iter([1, 3])

        async def browser(args, decide):
            length = next(lengths)
            path = self.root / f"{length}.jsonl"
            for state in write_round(path, match_id=f"Match{length}")[:length]:
                decide(state)
            return path

        episodes = sorted(await self.collect(browser), key=lambda episode: len(episode.actions))
        self.args.reward_scale = 1.0
        self.args.gae_lambda = 1.0
        *_, returns = live_train.training_tensors(episodes, self.args)
        # With no discounting, the first round's lone return includes only its own profit.
        torch.testing.assert_close(returns, torch.tensor([-27.0, -27.0, 7.0, 0.0]))

    def pretrained(self):
        args = SimpleNamespace(
            architecture="transformer", maker=True, device="cpu", horizon=24, reward_scale=10.0,
        )
        save_checkpoint(self.source, self.policy, torch.optim.Adam(self.policy.parameters()),
                        args, self.config, 250, 24000, 1000, [])

    async def test_no_valid_rounds_skip_optimizer_and_keep_pretrained_weights(self):
        self.pretrained()
        original = self.source.read_bytes()
        attempts = []

        async def browser(args, decide):
            attempts.append(True)
            return self.record(f"Match{len(attempts)}", decide, incomplete=True)

        with patch.object(live_train, "optimize") as optimize:
            with self.assertRaises(RuntimeError):
                await asyncio.wait_for(live_train.train(self.args, browser), timeout=5)
            optimize.assert_not_called()
        self.assertEqual(len(attempts), 4)
        self.assertFalse(self.destination.exists())
        self.assertFalse(self.args.data_dir.exists())
        self.assertEqual(original, self.source.read_bytes())

    async def test_transformer_finetune_and_resume_from_live_checkpoint(self):
        self.pretrained()
        original = self.source.read_bytes()
        calls = []

        async def browser(args, decide):
            calls.append(True)
            return self.record(f"Match{len(calls)}", decide)

        for update in (1, 2):
            args = self.args if update == 1 else self.options(resume=True)
            args.export = False
            plot = live_train.TrainingPlot(self.destination.with_suffix(".png"), show=False)
            with patch.object(live_train, "TrainingPlot", return_value=plot):
                await live_train.train(args, browser)
            self.assertEqual(plot.series["mean_profit_update"][1], list(range(1, update + 1)))
            checkpoint = torch.load(self.destination, map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["update"], update)
            self.assertEqual(checkpoint["episodes"], 2 * update)
            self.assertEqual(checkpoint["decisions"], 6 * update)
            self.assertTrue(checkpoint["args"]["live"])
            self.assertTrue(checkpoint["optimizer"]["state"])
            restored = checkpoint_maker(checkpoint, ACTION_COUNT)
            self.assertEqual(restored.architecture, "transformer")
            self.assertEqual(restored.prior_strength, self.policy.prior_strength)
            self.assertFalse(torch.equal(restored.critic.weight, self.policy.critic.weight))
        self.assertEqual(len(calls), 4)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertTrue(self.destination.with_suffix(".png").is_file())
        self.assertEqual(len(self.destination.with_suffix(".jsonl").read_text().splitlines()), 2)
