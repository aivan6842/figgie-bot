"""Learn per-action expected profit from simulator counterfactuals."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from strategies.inventory_policy import inventory_action
from strategies.profit_policy import ProfitPolicy, profit_priors

from ..paths import STRATEGY_ARTIFACTS
from .client import DEFAULT_URL, OpponentClient
from .environment import TradingEnvironment
from .evaluate import paired_comparison, score_round
from .observation import PASS
from .profit_signal import action_profit_deltas, response_profit_deltas
from .train import advance, learner_inputs, opponent_order, save_checkpoint
from .training_plot import TrainingPlot


@torch.no_grad()
def collect(policy, envs, observations, pool, configuration, device, args, teacher_rate, response_rng):
    features, masks, targets, priors = [], [], [], []
    profits, expected_profits = [], []
    model_gains, oracle_gains, take_rates = [], [], []
    for _ in range(args.steps):
        batch, legal = learner_inputs(observations, configuration, device)
        prior = profit_priors(observations, device)
        if args.response_steps:
            seeds = response_rng.integers(0, 2**63, (len(envs), args.response_samples)).tolist()
            lookahead = partial(response_profit_deltas, steps=args.response_steps)
            labels = list(pool.map(lookahead, envs, observations, seeds))
        else:
            labels = [action_profit_deltas(env, obs) for env, obs in zip(envs, observations)]
        deltas = torch.as_tensor(np.stack(labels), device=device)
        model_edges = policy.action_edges(policy.body(batch), prior)
        model_action = model_edges.masked_fill(~legal, -torch.inf).argmax(dim=1)
        teacher_action = deltas.argmax(dim=1)
        random_action = torch.multinomial(legal.float(), 1).squeeze(1)
        best_profit = deltas.gather(1, teacher_action[:, None]).squeeze(1)
        model_profit = deltas.gather(1, model_action[:, None]).squeeze(1)
        model_gains.append(model_profit)
        oracle_gains.append(best_profit)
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
        torch.cat(model_gains).mean().item(), torch.cat(oracle_gains).mean().item(),
        torch.cat(take_rates).float().mean().item(),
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


def validation_round(opponent, horizon, seed, action):
    env = TradingEnvironment(opponent, horizon=horizon, reward_mode="expected")
    return score_round(env, seed, action)


def validate(policy, pool, opponent, configuration, args, seeds, baseline):
    device = torch.device("cpu")
    evaluator = deepcopy(policy).to(device).eval()

    @torch.inference_mode()
    def greedy(observation):
        features, legal = learner_inputs([observation], configuration, device)
        edges = evaluator.action_edges(evaluator.body(features), profit_priors([observation], device))
        return edges.masked_fill(~legal, -torch.inf).argmax(dim=1).item()

    play = partial(validation_round, opponent, args.horizon, action=greedy)
    realized, expected, takes = np.asarray(list(pool.map(play, seeds))).T
    comparison = paired_comparison(expected, baseline)
    return {
        "validation_realized_profit": float(realized.mean()),
        "validation_expected_profit": float(expected.mean()),
        "validation_inventory_profit": float(baseline.mean()),
        "validation_expected_lift": comparison["mean_difference"],
        "validation_expected_lift_ci95": comparison["approximate_ci95"],
        "validation_profitable_round_fraction": float((realized > 0).mean()),
        "validation_mean_takes": float(takes.mean()),
    }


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
    response_rng = np.random.default_rng([args.seed, 1])
    observations = [env.reset(seed=int(seed.generate_state(1)[0])) for env, seed in zip(envs, seeds)]
    features, legal = learner_inputs(observations, configuration, device)
    policy = ProfitPolicy(features.shape[1], legal.shape[1], args.profit_scale).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate)
    recent, recent_expected = deque(maxlen=100), deque(maxlen=100)
    decisions, episodes, completed = 0, 0, 0
    validation_seeds = range(args.validation_seed, args.validation_seed + args.validation_rounds)
    best_lift = 0.0
    best_path = args.checkpoint.with_name(f"{args.checkpoint.stem}-best{args.checkpoint.suffix}")
    try:
        with ThreadPoolExecutor(max_workers=args.envs) as pool:
            if validation_seeds:
                baseline_play = partial(validation_round, opponent, args.horizon, action=inventory_action)
                baseline = np.asarray(list(pool.map(baseline_play, validation_seeds)))[:, 1]
            for update in range(1, args.updates + 1):
                teacher_rate = args.teacher_rate * max(0, 1 - (update - 1) / args.teacher_updates)
                observations, features, legal, targets, priors, profits, expected, gain, oracle, take_rate = collect(
                    policy, envs, observations, pool, configuration, device, args, teacher_rate, response_rng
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
                    "mean_action_regret": oracle - gain,
                    "mean_model_action_gain": gain,
                    "mean_oracle_action_gain": oracle,
                    "model_take_rate": take_rate,
                    "teacher_rate": teacher_rate,
                }
                completed = update
                if validation_seeds and (update == 1 or update % args.validate_every == 0 or update == args.updates):
                    validation = validate(policy, pool, opponent, configuration, args, validation_seeds, baseline)
                    metrics.update(validation)
                    lift = validation["validation_expected_lift"]
                    if lift > best_lift:
                        best_lift = lift
                        save_checkpoint(best_path, policy, optimizer, args, configuration, update,
                                        decisions, episodes, recent)
                        metrics["validation_best_checkpoint"] = str(best_path)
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
    parser.add_argument("--response-steps", type=int, default=0,
                        help="simulated learner decisions per trade label, 0 uses immediate settlement")
    parser.add_argument("--response-samples", type=int, default=2, help="paired simulator rollouts per trade label")
    parser.add_argument("--teacher-rate", type=float, default=0.7)
    parser.add_argument("--teacher-updates", type=int, default=20)
    parser.add_argument("--explore", type=float, default=0.05, help="fraction of random legal training actions")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=STRATEGY_ARTIFACTS / "profit-policy.pt")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--validation-rounds", type=int, default=32, help="paired rounds per check, 0 disables")
    parser.add_argument("--validation-seed", type=int, default=200000)
    parser.add_argument("--validate-every", type=int, default=10)
    parser.add_argument("--plot-path", type=Path)
    parser.add_argument("--no-plot-window", action="store_true")
    args = parser.parse_args()

    for key in ("envs", "horizon", "steps", "updates", "epochs", "minibatch_size",
                "teacher_updates", "torch_threads", "save_every", "validate_every", "response_samples"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    for key in ("profit_scale", "learning_rate"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be finite and positive")
    if not (0 <= args.teacher_rate <= 1 and 0 <= args.explore <= 1
            and args.teacher_rate + args.explore <= 1):
        parser.error("--teacher-rate and --explore must be nonnegative and sum to at most 1")
    if min(args.seed, args.validation_seed, args.validation_rounds, args.response_steps) < 0:
        parser.error("seeds, --validation-rounds, and --response-steps must be nonnegative")

    plot_path = args.plot_path or args.checkpoint.with_name(f"{args.checkpoint.stem}-training.png")
    target_name = f"{args.response_steps}-decision rollout" if args.response_steps else "Immediate"
    plot = TrainingPlot(
        plot_path, show=not args.no_plot_window, title="Counterfactual profit training", expected_profit=True,
        extra_panels=(
            ("Action-value regression", (("regression_loss", "Smooth L1"),)),
            ("Greedy model action regret (chips)", (("mean_action_regret", "Vs. simulator oracle"),)),
            ("Action rates", (("model_take_rate", "Greedy model take rate"), ("teacher_rate", "Oracle rollout share"))),
        ),
        diagnostic_panels=(
            (f"{target_name} target (chips per decision vs pass)", (
                ("mean_model_action_gain", "Greedy model action"),
                ("mean_oracle_action_gain", "Best legal action"),
            )),
        ) + ((
            "Greedy validation (expected chips per round)", (
                ("validation_expected_profit", "Learned"),
                ("validation_inventory_profit", "Inventory baseline"),
            )
        ),) * bool(args.validation_rounds),
    )
    try:
        train(args, plot)
    except KeyboardInterrupt:
        parser.exit(130, "Training interrupted.\n")
    finally:
        plot.save()


if __name__ == "__main__":
    main()
