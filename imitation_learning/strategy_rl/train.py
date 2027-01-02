"""Train a masked PPO policy against a shared frozen opponent service."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn

from strategies.inventory_policy import goal_probabilities
from strategies.maker_policy import ACTION_COUNT, QUOTE_START, apply_quote, maker_inputs
from strategies.profit_policy import ActorCritic, MakerActorCritic, trade_history

from ..paths import STRATEGY_ARTIFACTS
from .client import DEFAULT_URL, OpponentClient
from .environment import Order, TradingEnvironment
from .observation import SLOTS


RULESET = "figgie-40-v1"


def check_ruleset(checkpoint):
    if checkpoint.get("ruleset") != RULESET:
        raise ValueError(
            "Incompatible strategy checkpoint. Train a fresh policy with the 40-card rules "
            "and updated public features before resuming, evaluating or playing live."
        )


def opponent_order(client, configuration, observation, rng):
    local, shared, legal = observation.features(configuration)
    if not legal.any():
        return None
    seed = rng.getrandbits(64)
    action = client.sample(local, shared, legal, seed=seed)
    if not 0 <= action < len(legal) or not legal[action]:
        raise ValueError(f"Opponent service returned illegal action {action}")
    kind, slot = divmod(action, SLOTS)
    return Order("take" if kind else "quote", slot)


def maker_strength(update, start, end, decay_updates):
    if not decay_updates:
        return start
    fraction = min(1.0, (update - 1) / (decay_updates - 1))
    return start + (end - start) * fraction


def learner_inputs(observations, configuration, device, maker=False, architecture="mlp"):
    features, masks = [], []
    for observation in observations:
        observation = observation.for_learner()
        local, shared, _ = observation.features(configuration)
        parts = [local.ravel(), shared, np.asarray(goal_probabilities(observation), dtype=np.float32)]
        if architecture == "transformer":
            parts.insert(0, trade_history(observation))
        mask = observation.legal
        if maker:
            prices, baseline = maker_inputs(observation)
            prior = np.zeros(ACTION_COUNT, dtype=np.float32)
            prior[baseline] = 1.0
            parts.extend((np.asarray(prices, dtype=np.float32) / 99, prior))
            mask = (*mask, *(price > 0 for price in prices))
        features.append(np.concatenate(parts))
        masks.append(mask)
    legal = np.asarray(masks, dtype=bool)
    return (
        torch.as_tensor(np.stack(features), dtype=torch.float32, device=device),
        torch.as_tensor(legal, device=device),
    )


def step_action(env, observation, action):
    if action >= QUOTE_START:
        if observation is None:
            raise ValueError("A quote action requires the current observation")
        action = apply_quote(env, observation, action)
    return env.step(action)


def advance(env, action, observation=None):
    observation, reward, done = step_action(env, observation, action)
    profit = env.realized_profit
    if done:
        observation = env.reset()
    return observation, reward, done, profit


def collect(policy, envs, observations, pool, configuration, device, steps, maker=False):
    features, masks, actions, log_probs, values, rewards, terminals = ([] for _ in range(7))
    architecture = getattr(policy, "architecture", "mlp")
    profits = []
    with torch.no_grad():
        for _ in range(steps):
            batch, legal = learner_inputs(observations, configuration, device, maker, architecture)
            distribution, value = policy(batch, legal)
            action = distribution.sample()
            results = list(pool.map(advance, envs, action.tolist(), observations))
            observations, reward, done, realized = zip(*results)
            profits.extend(profit for profit in realized if profit is not None)
            features.append(batch)
            masks.append(legal)
            actions.append(action)
            log_probs.append(distribution.log_prob(action))
            values.append(value)
            rewards.append(reward)
            terminals.append(done)
        batch, legal = learner_inputs(observations, configuration, device, maker, architecture)
        _, next_value = policy(batch, legal)

    return (
        observations,
        torch.stack(features),
        torch.stack(masks),
        torch.stack(actions),
        torch.stack(log_probs),
        torch.stack(values),
        torch.tensor(rewards, dtype=torch.float32, device=device),
        torch.tensor(terminals, dtype=torch.bool, device=device),
        next_value,
        profits,
    )


def advantages_and_returns(rewards, terminals, values, next_value, gamma, gae_lambda):
    advantages = torch.empty_like(rewards)
    accumulator = torch.zeros_like(next_value)
    for index in reversed(range(len(rewards))):
        continuation = ~terminals[index]
        delta = rewards[index] + gamma * continuation * next_value - values[index]
        accumulator = delta + gamma * gae_lambda * continuation * accumulator
        advantages[index] = accumulator
        next_value = values[index]
    return advantages, advantages + values


def optimize(policy, optimizer, tensors, args):
    features, legal, actions, old_log_probs, advantages, returns = tensors
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    metrics = []
    for _ in range(args.epochs):
        permutation = torch.randperm(len(actions), device=actions.device)
        for indices in permutation.split(args.minibatch_size):
            distribution, predicted = policy(features[indices], legal[indices])
            ratio = (distribution.log_prob(actions[indices]) - old_log_probs[indices]).exp()
            advantage = advantages[indices]
            unclipped = ratio * advantage
            clipped = ratio.clamp(1 - args.clip, 1 + args.clip) * advantage
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = nn.functional.mse_loss(predicted, returns[indices])
            entropy = distribution.entropy().mean()
            loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            metrics.append(torch.stack((policy_loss.detach(), value_loss.detach(), entropy.detach())))
    return torch.stack(metrics).mean(0).tolist()


def save_checkpoint(path, policy, optimizer, args, configuration, update, decisions, episodes, profits, validation=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ruleset": RULESET,
        "policy": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "feature_configuration": vars(configuration),
        "update": update,
        "decisions": decisions,
        "episodes": episodes,
        "recent_profits": list(profits),
        "rng": torch.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state(args.device) if torch.device(args.device).type == "cuda" else None
        ),
    }
    if isinstance(policy, MakerActorCritic):
        payload["prior_strength"] = policy.prior_strength
    if validation is not None:
        payload["validation_realized_gain"] = validation["validation_realized_gain"]
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            torch.save(payload, temporary)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def validate_maker(policy, opponent, configuration, device, pool, args):
    from .evaluate import paired_comparison, score_round

    def score(seed):
        env = TradingEnvironment(opponent, horizon=args.horizon, reward_mode="realized")

        matches = []

        def choose(observation):
            with torch.inference_mode():
                features, legal = learner_inputs([observation], configuration, device, maker=True, architecture=policy.architecture)
                distribution, _ = policy(features, legal)
                action = distribution.logits.argmax(dim=-1).item()
                matches.append(action == maker_inputs(observation)[1])
                return action

        learned = score_round(env, seed, choose)
        baseline = score_round(env, seed, lambda observation: maker_inputs(observation)[1])
        return learned[0], baseline[0], np.mean(matches)

    seeds = range(args.validation_seed, args.validation_seed + args.validation_rounds)
    learned, baseline, agreement = np.asarray(list(pool.map(score, seeds))).T
    paired = paired_comparison(learned, baseline)
    return {
        "validation_maker_agreement": float(agreement.mean()),
        "validation_policy_profit": float(learned.mean()),
        "validation_maker_profit": float(baseline.mean()),
        "validation_realized_gain": paired["mean_difference"],
        "validation_realized_gain_ci95": paired["approximate_ci95"],
    }


def train(args, checkpoint=None, plot=None):
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    client = OpponentClient(args.opponent_url)
    configuration = client.configuration()
    device = torch.device(args.device)
    opponent = partial(opponent_order, client, configuration)
    envs = [
        TradingEnvironment(opponent, horizon=args.horizon, reward_mode=args.reward_mode)
        for _ in range(args.envs)
    ]
    start_update, decisions, episodes = 0, 0, 0
    recent_profits = deque(maxlen=100)
    if checkpoint is not None:
        if checkpoint["feature_configuration"] != vars(configuration):
            raise ValueError("Opponent feature configuration differs from the training checkpoint")
        start_update = checkpoint["update"]
        decisions = checkpoint["decisions"]
        episodes = checkpoint["episodes"]
        recent_profits.extend(checkpoint["recent_profits"])

    seeds = np.random.SeedSequence([args.seed, start_update]).spawn(args.envs)
    observations = [env.reset(seed=int(seed.generate_state(1)[0])) for env, seed in zip(envs, seeds)]
    maker = args.maker
    features, legal = learner_inputs(observations, configuration, device, maker, args.architecture)
    if maker:
        policy = MakerActorCritic(features.shape[1], legal.shape[1], args.architecture)
    else:
        policy = ActorCritic(features.shape[1], legal.shape[1])
    policy.to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate, eps=1e-5)
    if checkpoint is not None:
        policy.load_state_dict(checkpoint["policy"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate
        torch.set_rng_state(checkpoint["rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)

    best_gain = 0.0
    with ThreadPoolExecutor(max_workers=args.envs) as pool:
        for update in range(start_update + 1, args.updates + 1):
            if maker:
                policy.prior_strength = maker_strength(
                    update, args.prior_start, args.prior_end, args.prior_decay_updates
                )
            observations, features, legal, actions, log_probs, values, rewards, terminals, next_value, profits = (
                collect(policy, envs, observations, pool, configuration, device, args.steps, maker)
            )
            advantages, returns = advantages_and_returns(
                rewards / args.reward_scale, terminals, values, next_value, args.gamma, args.gae_lambda
            )
            policy_loss, value_loss, entropy = optimize(
                policy,
                optimizer,
                (
                    features.flatten(0, 1), legal.flatten(0, 1), actions.flatten(),
                    log_probs.flatten(), advantages.flatten(), returns.flatten(),
                ),
                args,
            )
            recent_profits.extend(profits)
            decisions += actions.numel()
            episodes += len(profits)
            metrics = {
                "update": update,
                "decisions": decisions,
                "episodes": episodes,
                "mean_profit_last_100_rounds": (
                    sum(recent_profits) / len(recent_profits) if recent_profits else None
                ),
                "mean_profit_update": sum(profits) / len(profits) if profits else None,
                "mean_ppo_reward": (rewards.mean() / args.reward_scale).item(),
                "quote_action_rate": (actions >= QUOTE_START).float().mean().item() if maker else None,
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy,
            }
            if maker:
                metrics["prior_strength"] = policy.prior_strength
            if maker and args.validation_rounds and (update % args.validate_every == 0 or update == args.updates):
                metrics.update(validate_maker(policy, opponent, configuration, device, pool, args))
                gain = metrics["validation_realized_gain"]
                if gain > best_gain:
                    best_gain = gain
                    best_path = args.checkpoint.with_name(f"{args.checkpoint.stem}-best{args.checkpoint.suffix}")
                    if checkpoint is not None and best_path.exists():
                        previous = torch.load(best_path, map_location="cpu", weights_only=True)
                        if previous.get("ruleset") == RULESET and gain <= previous.get("validation_realized_gain", 0.0):
                            best_path = None
                    if best_path is not None:
                        save_checkpoint(
                            best_path, policy, optimizer, args, configuration, update,
                            decisions, episodes, recent_profits, validation=metrics,
                        )
            print(json.dumps(metrics), flush=True)
            if plot is not None:
                plot.record(metrics)
            if update % args.save_every == 0 or update == args.updates:
                save_checkpoint(
                    args.checkpoint, policy, optimizer, args, configuration, update,
                    decisions, episodes, recent_profits,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponent-url", default=DEFAULT_URL)
    parser.add_argument("--validation-rounds", type=int, default=64, help="paired maker validation rounds, 0 disables")
    parser.add_argument("--validation-seed", type=int, default=400000)
    parser.add_argument("--validate-every", type=int, default=10)
    parser.add_argument("--maker", action="store_true", help="enable passive quotes and warm-start from the maker heuristic")
    parser.add_argument("--architecture", choices=("mlp", "transformer"), default="mlp")
    parser.add_argument("--prior-start", type=float, default=5.0)
    parser.add_argument("--prior-end", type=float, default=0.0)
    parser.add_argument("--prior-decay-updates", type=int, default=0,
                        help="linearly decay maker bonus through this update (0 keeps it fixed)")
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=24, help="learner decisions per round")
    parser.add_argument("--steps", type=int, default=64, help="decisions per environment per update")
    parser.add_argument("--updates", type=int, default=100, help="total PPO updates, including resumed updates")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--reward-mode", choices=("realized", "dense"), default="realized")
    parser.add_argument("--reward-scale", type=float, default=1.0, help="divide PPO rewards by this value")
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--plot-path", type=Path, help="PNG path, default: <checkpoint-stem>-training.png")
    parser.add_argument("--no-plot-window", action="store_true", help="save the PNG without opening a window")
    args = parser.parse_args()
    checkpoint = None
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        try:
            check_ruleset(checkpoint)
        except ValueError as exc:
            parser.error(str(exc))
        if checkpoint["args"].get("live"):
            parser.error("resume live checkpoints with imitation_learning.strategy_rl.live_train")
        if checkpoint["args"].get("algorithm", "ppo") != "ppo":
            parser.error("--resume requires a PPO checkpoint")
        inherited = {
            key: value for key, value in checkpoint["args"].items()
            if key not in {"checkpoint", "resume", "updates", "plot_path", "no_plot_window"}
        }
        parser.set_defaults(**inherited)
        args = parser.parse_args()
    if checkpoint and args.architecture != checkpoint["args"].get("architecture", "mlp"):
        parser.error("start a fresh checkpoint to change architecture")
    if not args.maker and (args.architecture != "mlp" or args.prior_decay_updates):
        parser.error("the transformer and maker prior require --maker")
    if args.prior_decay_updates < 0 or args.prior_decay_updates == 1:
        parser.error("--prior-decay-updates must be 0 or at least 2")
    if not all(math.isfinite(v) and v >= 0 for v in (args.prior_start, args.prior_end)):
        parser.error("prior strengths must be finite and nonnegative")
    if args.checkpoint is None:
        stem = "maker-ppo-figgie" if args.maker else "ppo-figgie"
        if args.architecture == "transformer":
            stem += "-transformer"
        if args.prior_decay_updates:
            stem += "-decay"
        args.checkpoint = args.resume or STRATEGY_ARTIFACTS / f"{stem}.pt"
    for key in ("envs", "horizon", "steps", "updates", "epochs", "minibatch_size", "torch_threads", "save_every", "validate_every"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.validation_rounds < 0 or args.validation_seed < 0:
        parser.error("validation rounds and seed must be nonnegative")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    for key in ("gamma", "gae_lambda", "clip"):
        if not 0 <= getattr(args, key) <= 1:
            parser.error(f"--{key.replace('_', '-')} must be between zero and one")
    if checkpoint is not None and args.updates <= checkpoint["update"]:
        parser.error("--updates must exceed the last update in the resumed checkpoint")
    if not math.isfinite(args.reward_scale) or args.reward_scale <= 0:
        parser.error("--reward-scale must be finite and positive")
    if args.reward_mode == "dense" and args.gamma != 1:
        parser.error("--reward-mode dense requires --gamma 1 to preserve round profit")
    if checkpoint is not None and args.maker != checkpoint["args"].get("maker", False):
        parser.error("start a fresh checkpoint to change the PPO action space")
    if checkpoint is not None and (
        args.reward_mode != checkpoint["args"].get("reward_mode", "realized")
        or args.reward_scale != checkpoint["args"].get("reward_scale", 1.0)
    ):
        parser.error("start a fresh checkpoint to change the PPO reward mode or scale")
    from .training_plot import TrainingPlot

    plot_path = args.plot_path or args.checkpoint.with_name(f"{args.checkpoint.stem}-training.png")
    diagnostics = [(f"PPO reward per decision ({args.reward_mode}, scaled)", (
        ("mean_ppo_reward", "Mean optimizer reward"),
    ))]
    if args.maker:
        diagnostics.append(("Quote action rate", (("quote_action_rate", "Fraction of decisions"),)))
    if args.maker and args.validation_rounds:
        diagnostics.extend((
            ("Paired validation profit (chips per round)", (
                ("validation_policy_profit", "PPO"),
                ("validation_maker_profit", "Original maker"),
            )),
            ("Greedy maker agreement (fraction)", (("validation_maker_agreement", "Agreement"),)),
            ("Validation gain (PPO minus maker)", (
                ("validation_realized_gain", "Paired difference"),
            )),
        ))
    if args.maker:
        diagnostics.append(("Maker prior strength", (("prior_strength", "Logit bonus"),)))
    plot = TrainingPlot(plot_path, show=not args.no_plot_window, diagnostic_panels=diagnostics)
    try:
        train(args, checkpoint, plot)
    except KeyboardInterrupt:
        parser.exit(130, "Training interrupted.\n")
    finally:
        plot.save()


if __name__ == "__main__":
    main()
