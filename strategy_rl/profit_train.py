"""Learn per-action expected profit from simulator counterfactuals."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn import functional as F

from .client import DEFAULT_URL, OpponentClient
from .environment import TradingEnvironment
from .inventory_policy import inventory_edges
from .observation import PASS
from .profit_signal import action_profit_deltas
from .train import ActorCritic, advance, learner_inputs, opponent_order, save_checkpoint
from .training_plot import TrainingPlot


def profit_priors(observations, device):
    return torch.as_tensor(
        np.stack([inventory_edges(observation) for observation in observations]),
        dtype=torch.float32, device=device,
    )


class ProfitPolicy(ActorCritic):
    """Adjust the public inventory valuation with a learned payout residual."""

    def __init__(self, input_size, action_count, profit_scale=10.0):
        super().__init__(input_size, action_count)
        self.profit_scale = profit_scale
        torch.nn.init.zeros_(self.actor.weight)
        torch.nn.init.zeros_(self.actor.bias)

    def action_edges(self, hidden, priors):
        residual = self.actor(hidden)
        residual = residual - residual[:, PASS:PASS + 1]
        # The prior already includes the exact trade cash flow. The residual
        # learns only the difference in marginal payouts, relative to passing.
        return residual + priors / self.profit_scale

    def forward(self, features, legal, priors):
        hidden = self.body(features)
        logits = self.action_edges(hidden, priors).masked_fill(~legal, -torch.inf)
        return Categorical(logits=logits), self.critic(hidden).squeeze(-1)


@torch.no_grad()
def collect(policy, envs, observations, pool, configuration, device, args, teacher_rate):
    features, masks, targets, priors = [], [], [], []
    profits, expected_profits = [], []
    model_regrets, take_rates = [], []
    for _ in range(args.steps):
        batch, legal = learner_inputs(observations, configuration, device)
        prior = profit_priors(observations, device)
        deltas = torch.as_tensor(
            np.stack([action_profit_deltas(env, obs) for env, obs in zip(envs, observations)]),
            device=device,
        )
        model_edges = policy.action_edges(policy.body(batch), prior)
        model_action = model_edges.masked_fill(~legal, -torch.inf).argmax(dim=1)
        teacher_action = deltas.argmax(dim=1)
        random_action = torch.multinomial(legal.float(), 1).squeeze(1)
        best_profit = deltas.gather(1, teacher_action[:, None]).squeeze(1)
        model_profit = deltas.gather(1, model_action[:, None]).squeeze(1)
        model_regrets.append(best_profit - model_profit)
        take_rates.append(model_action.ne(PASS))
        mix = torch.rand(len(envs), device=device)
        chosen = torch.where(mix < teacher_rate, teacher_action, model_action)
        chosen = torch.where(mix >= 1 - args.explore, random_action, chosen)
        observations, rewards, finished, realized = zip(*pool.map(advance, envs, chosen.tolist()))
        profits.extend(profit for profit in realized if profit is not None)
        expected_profits.extend(reward for reward, done in zip(rewards, finished) if done)
        features.append(batch)
        masks.append(legal)
        targets.append(deltas)
        priors.append(prior)

    return (
        observations, torch.cat(features), torch.cat(masks), torch.cat(targets), torch.cat(priors),
        profits, expected_profits,
        torch.cat(model_regrets).mean().item(), torch.cat(take_rates).float().mean().item(),
    )


def optimize(policy, optimizer, features, legal, targets, priors, args):
    # Pass is the zero reference. Train on the other executable alternatives.
    trade_mask = legal.clone()
    trade_mask[:, PASS] = False
    loss_sum, count = 0.0, 0
    for _ in range(args.epochs):
        rows = torch.randperm(len(features), device=features.device)
        for indices in rows.split(args.minibatch_size):
            mask = trade_mask[indices]
            if not mask.any():
                continue
            hidden = policy.body(features[indices])
            predictions = policy.action_edges(hidden, priors[indices])[mask]
            labels = targets[indices][mask] / args.profit_scale
            loss = F.smooth_l1_loss(predictions, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            examples = labels.numel()
            loss_sum += loss.detach().item() * examples
            count += examples
    return loss_sum / count if count else None


def train(args, plot):
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    client = OpponentClient(args.opponent_url)
    configuration = client.configuration()
    opponent = partial(opponent_order, client, configuration)
    envs = [
        TradingEnvironment(opponent, horizon=args.horizon, reward_mode="expected")
        for _ in range(args.envs)
    ]
    seeds = np.random.SeedSequence(args.seed).spawn(args.envs)
    observations = [env.reset(seed=int(seed.generate_state(1)[0])) for env, seed in zip(envs, seeds)]
    features, legal = learner_inputs(observations, configuration, device)
    policy = ProfitPolicy(features.shape[1], legal.shape[1], args.profit_scale).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate)
    recent, recent_expected = deque(maxlen=100), deque(maxlen=100)
    decisions, episodes, completed = 0, 0, 0
    try:
        with ThreadPoolExecutor(max_workers=args.envs) as pool:
            for update in range(1, args.updates + 1):
                teacher_rate = args.teacher_rate * max(0, 1 - (update - 1) / args.teacher_updates)
                observations, features, legal, targets, priors, profits, expected, regret, take_rate = collect(
                    policy, envs, observations, pool, configuration, device, args, teacher_rate
                )
                loss = optimize(policy, optimizer, features, legal, targets, priors, args)
                decisions += len(features)
                recent.extend(profits)
                recent_expected.extend(expected)
                episodes += len(profits)
                metrics = {
                    "update": update,
                    "decisions": decisions,
                    "episodes": episodes,
                    "mean_profit_update": float(np.mean(profits)) if profits else None,
                    "mean_profit_last_100_rounds": float(np.mean(recent)) if recent else None,
                    "mean_expected_last_100_rounds": float(np.mean(recent_expected)) if recent_expected else None,
                    "regression_loss": loss,
                    "mean_action_regret": regret,
                    "model_take_rate": take_rate,
                    "teacher_rate": teacher_rate,
                }
                completed = update
                print(json.dumps(metrics), flush=True)
                plot.record(metrics)
                if update % args.save_every == 0:
                    save_checkpoint(args.checkpoint, policy, optimizer, args, configuration, update,
                                    decisions, episodes, recent)
    finally:
        if completed:
            save_checkpoint(args.checkpoint, policy, optimizer, args, configuration, completed,
                            decisions, episodes, recent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(algorithm="counterfactual_profit")
    parser.add_argument("--opponent-url", default=DEFAULT_URL)
    parser.add_argument("--envs", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--profit-scale", type=float, default=10, help="chips per unit of prediction")
    parser.add_argument("--teacher-rate", type=float, default=0.7)
    parser.add_argument("--teacher-updates", type=int, default=20)
    parser.add_argument("--explore", type=float, default=0.05, help="fraction of random legal training actions")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=Path("profit-policy.pt"))
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--plot-path", type=Path)
    parser.add_argument("--no-plot-window", action="store_true")
    args = parser.parse_args()

    for key in ("envs", "horizon", "steps", "updates", "epochs", "minibatch_size",
                "teacher_updates", "torch_threads", "save_every"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    for key in ("profit_scale", "learning_rate"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be finite and positive")
    if not (0 <= args.teacher_rate <= 1 and 0 <= args.explore <= 1
            and args.teacher_rate + args.explore <= 1):
        parser.error("--teacher-rate and --explore must be nonnegative and sum to at most 1")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    plot_path = args.plot_path or args.checkpoint.with_name(f"{args.checkpoint.stem}-training.png")
    plot = TrainingPlot(
        plot_path, show=not args.no_plot_window, title="Counterfactual profit training", expected_profit=True,
        extra_panels=(
            ("Action-value regression", (("regression_loss", "Smooth L1"),)),
            ("Greedy model action regret (chips)", (("mean_action_regret", "Vs. simulator oracle"),)),
            ("Action rates", (("model_take_rate", "Greedy model take rate"), ("teacher_rate", "Oracle rollout share"))),
        ),
    )
    try:
        train(args, plot)
    except KeyboardInterrupt:
        parser.exit(130, "Training interrupted.\n")
    finally:
        plot.save()


if __name__ == "__main__":
    main()
