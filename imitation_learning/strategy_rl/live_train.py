"""Fine-tune a maker PPO policy in private, four-player Playwright games."""

import argparse
import asyncio
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from imitation_learning.paths import RESEARCH_ROOT, STRATEGY_ARTIFACTS
from strategies.maker_policy import ACTION_COUNT
from strategies.maker_ppo import decode_action, observe_live
from strategies.profit_policy import checkpoint_maker
from .live_export import export_verified
from .live_rewards import validate_round
from .train import (advantages_and_returns, check_ruleset, learner_inputs, optimize,
                    save_checkpoint)
from .training_plot import TrainingPlot


@dataclass
class Episode:
    path: Path
    features: torch.Tensor
    legal: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    exported: Path | None = None


class Rollout:
    """Private, provisional steps for one browser. Never shared across retries."""

    def __init__(self, policy, configuration, device):
        self.policy = policy
        self.configuration = configuration
        self.device = device
        self.trades = ()
        self.steps = []

    @torch.no_grad()
    def __call__(self, state):
        observation, self.trades = observe_live(state, self.trades)
        features, legal = learner_inputs(
            [observation], self.configuration, self.device, True, self.policy.architecture
        )
        distribution, value = self.policy(features, legal)
        action = distribution.sample()
        order = decode_action(observation, action.item())
        self.steps.append((state, features, legal, action, distribution.log_prob(action), value))
        return order

    def discard(self):
        """The browser rejected a stale decision before submission."""
        self.steps.pop()


def finish_episode(path, rollout, reward_mode):
    if not rollout.steps:
        raise ValueError("No decisions in this round")
    states, *columns = zip(*rollout.steps)
    rewards = validate_round(path, states, reward_mode=reward_mode)
    if len(rewards) != len(states) or not all(map(math.isfinite, rewards)):
        raise ValueError("Unusable reward sequence")
    return Episode(path, *(torch.cat(column).cpu() for column in columns),
                   torch.tensor(rewards, dtype=torch.float32))


async def collect_batch(args, policy, configuration, run_game):
    """Freeze one policy for a batch. Replace failed games with fresh contexts."""
    semaphore = asyncio.Semaphore(args.workers)

    async def collect_one(slot):
        for attempt in range(args.retries + 1):
            if attempt:
                await asyncio.sleep(min(60, args.retry_delay * 2 ** min(attempt - 1, 6)))
            async with semaphore:
                rollout = Rollout(policy, configuration, args.device)
                path = None
                try:
                    path = await asyncio.wait_for(run_game(args, rollout), args.game_timeout)
                    episode = finish_episode(path, rollout, args.reward_mode)
                except Exception as exc:
                    print(f"Discarded game {slot}, attempt {attempt + 1}: "
                          f"{type(exc).__name__} {exc} ({path or 'no final recording'})",
                          file=sys.stderr, flush=True)
                    continue
                if args.export:
                    try:
                        episode.exported = await asyncio.to_thread(export_verified, path, args.data_dir)
                    except (OSError, ValueError) as exc:
                        # The original is already durable. Do not replay a good game because
                        # the second destination was unavailable.
                        print(f"Collector export failed for {path}: {exc}", file=sys.stderr, flush=True)
                print(f"Verified game {slot}: {path}", flush=True)
                return episode
        return None

    results = await asyncio.gather(*(collect_one(i + 1) for i in range(args.games_per_update)))
    episodes = [episode for episode in results if episode is not None]
    if not episodes:
        raise RuntimeError("No verified games after all retries. No PPO update was made.")
    return episodes


def training_tensors(episodes, args):
    """Compute GAE with a separate terminal boundary for each variable-length game."""
    batches = []
    for episode in episodes:
        rewards = episode.rewards / args.reward_scale
        terminal = torch.zeros_like(rewards, dtype=torch.bool)
        terminal[-1] = True
        advantages, returns = advantages_and_returns(
            rewards, terminal, episode.values, rewards.new_zeros(()), 1.0, args.gae_lambda
        )
        batches.append((episode.features, episode.legal, episode.actions,
                        episode.log_probs, advantages, returns))
    return tuple(torch.cat(column).to(args.device) for column in zip(*batches))


async def pump_window(plot):
    while True:
        await asyncio.sleep(0.2)
        if not plot.plt.fignum_exists(plot.figure.number):
            return
        plot.figure.canvas.flush_events()


async def train(args, run_game):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.resume or args.pretrained, map_location="cpu", weights_only=True)
    check_ruleset(checkpoint)
    source = checkpoint["args"]
    if not source.get("maker") or source.get("algorithm", "ppo") != "ppo":
        raise ValueError("Use a maker PPO checkpoint trained against the imitation opponents")
    if bool(args.resume) != bool(source.get("live")):
        raise ValueError("Use --resume for a live checkpoint and --pretrained for simulator PPO")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu.")
    policy = checkpoint_maker(checkpoint, ACTION_COUNT).to(args.device)
    configuration = SimpleNamespace(**checkpoint["feature_configuration"])
    args.live = args.maker = True
    args.architecture = policy.architecture
    args.horizon = source["horizon"]
    args.reward_scale = source["reward_scale"]
    args.pretraining_update = source["pretraining_update"] if args.resume else checkpoint["update"]
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate, eps=1e-5)
    start = decisions = games = 0
    recent = deque(maxlen=100)
    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate
        torch.set_rng_state(checkpoint["rng"])
        if args.device == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        start, decisions, games = (checkpoint[key] for key in ("update", "decisions", "episodes"))
        recent.extend(checkpoint["recent_profits"])
    if start >= args.updates:
        raise ValueError("--updates must exceed the last live update")
    print(f"Live {policy.architecture} PPO on {args.device}, prior {policy.prior_strength:.3f}, "
          f"starting at live update {start}, saving to {args.checkpoint}", flush=True)
    plot = TrainingPlot(args.checkpoint.with_suffix(".png"), show=not args.no_plot_window,
                        title="Live PPO · verified private rounds")
    log = args.checkpoint.with_suffix(".jsonl")
    if args.resume and log.exists():
        history = {}
        with log.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    metrics = json.loads(line)
                except json.JSONDecodeError:
                    print(f"Skipping a malformed metrics row in {log}", file=sys.stderr)
                    continue
                if 1 <= metrics["update"] <= start:
                    history[metrics["update"]] = metrics
        for update in sorted(history):
            plot.record(history[update])
    window = asyncio.create_task(pump_window(plot)) if plot.show else None
    try:
        for update in range(start + 1, args.updates + 1):
            policy.eval()
            episodes = await collect_batch(args, policy, configuration, run_game)
            tensors = training_tensors(episodes, args)
            policy.train()
            losses = optimize(policy, optimizer, tensors, args)
            if not all(map(math.isfinite, losses)) or not all(
                torch.isfinite(p).all() for p in policy.parameters()
            ):
                raise RuntimeError("Non-finite PPO update. Keeping the previous checkpoint.")
            profits = [episode.rewards.sum().item() for episode in episodes]
            recent.extend(profits)
            games += len(episodes)
            decisions += tensors[2].numel()
            save_checkpoint(args.checkpoint, policy, optimizer, args, configuration,
                            update, decisions, games, recent)
            metrics = dict(update=update, episodes=games, decisions=decisions,
                           verified=len(episodes), mean_profit_update=sum(profits) / len(profits),
                           mean_profit_last_100_rounds=sum(recent) / len(recent),
                           policy_loss=losses[0], value_loss=losses[1], entropy=losses[2],
                           learning_rate=optimizer.param_groups[0]["lr"],
                           recordings=[str(episode.path) for episode in episodes],
                           exports=[str(e.exported) if e.exported else None for e in episodes])
            line = json.dumps(metrics, allow_nan=False)
            print(line, flush=True)
            with log.open("a", encoding="utf-8") as stream:
                print(line, file=stream)
            plot.record(metrics)
    finally:
        if window:
            window.cancel()
            await asyncio.gather(window, return_exceptions=True)
        if plot.series["mean_profit_update"][1]:
            plot.save()
        else:
            plot.plt.close(plot.figure)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pretrained", type=Path, help="simulator maker PPO checkpoint")
    source.add_argument("--resume", type=Path, help="live PPO checkpoint")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--recordings", type=Path, help="per-attempt recording archive")
    parser.add_argument("--data-dir", type=Path, default=RESEARCH_ROOT.parent / "data",
                        help="collector destination for verified JSONL games")
    parser.add_argument("--export", action=argparse.BooleanOptionalAction, default=True,
                        help="publish verified games to the imitation dataset")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--games-per-update", type=int, default=4)
    parser.add_argument("--updates", type=int, default=1, help="total live updates including resumed ones")
    parser.add_argument("--round-timeout", type=float, default=420)
    parser.add_argument("--game-timeout", type=float, default=720, help="seconds including browser setup")
    parser.add_argument("--retries", type=int, default=2, help="additional attempts per failed game")
    parser.add_argument("--retry-delay", type=float, default=5)
    parser.add_argument("--decision-interval", type=float, default=1)
    parser.add_argument("--channel", help="Playwright browser channel, e.g. chrome")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--no-plot-window", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--reward-mode", choices=("dense", "realized"), default="dense")
    parser.add_argument("--learning-rate", type=float, default=5e-5,
                        help="Adam learning rate (new runs: 5e-5, resumes: checkpoint setting)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=128)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.1)
    parser.add_argument("--entropy-coef", type=float, default=0.001)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)["args"]
        parser.set_defaults(**{key: saved[key] for key in vars(args) if key in saved and key not in
                               {"pretrained", "checkpoint", "resume", "updates", "recordings"}})
        args = parser.parse_args(argv)
    args.checkpoint = args.checkpoint or args.resume or STRATEGY_ARTIFACTS / "live" / "maker-live.pt"
    args.recordings = args.recordings or args.checkpoint.parent / "recordings"
    if args.checkpoint.suffix != ".pt":
        parser.error("use a .pt checkpoint filename")
    if args.checkpoint.exists() and (not args.resume or args.checkpoint.resolve() != args.resume.resolve()):
        parser.error("output checkpoint exists, use --resume or a new filename")
    if min(args.games_per_update, args.workers, args.updates, args.epochs, args.minibatch_size) < 1:
        parser.error("worker, game, update, epoch and minibatch counts must be positive")
    if any(not math.isfinite(v) for v in vars(args).values() if isinstance(v, float)):
        parser.error("numeric options must be finite")
    if args.decision_interval < 0.1:
        parser.error("--decision-interval must be at least 0.1 seconds")
    if min(args.game_timeout, args.round_timeout, args.learning_rate) <= 0:
        parser.error("timeouts, decision interval and learning rate must be positive")
    if min(args.retry_delay, args.retries, args.entropy_coef, args.value_coef, args.seed) < 0:
        parser.error("retry settings, loss coefficients and seed must be nonnegative")
    if not 0 <= args.gae_lambda <= 1 or not 0 < args.clip <= 1:
        parser.error("invalid GAE or PPO clipping settings")
    return args


def main():
    from .live_browser import run_game
    args = parse_args()
    try:
        asyncio.run(train(args, run_game))
    except KeyboardInterrupt:
        print("Stopped. Only completed live updates were checkpointed.", file=sys.stderr)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
