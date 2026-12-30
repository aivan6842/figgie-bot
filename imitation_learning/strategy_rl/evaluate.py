"""Compare a trading policy and reference policies on paired sandbox rounds."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from .client import DEFAULT_URL, OpponentClient
from .environment import ANTE, TradingEnvironment, UNITS_PER_ASSET
from .observation import PASS
from strategies.maker_policy import QUOTE_START, maker_inputs
from strategies.profit_policy import ActorCritic, MakerActorCritic, ProfitPolicy, profit_priors
from .train import learner_inputs, opponent_order, step_action


def score_round(env, seed, choose_action):
    observation = env.reset(seed=seed)
    takes = 0
    while True:
        action = choose_action(observation)
        takes += PASS < action < QUOTE_START
        observation, expected, done = step_action(env, observation, action)
        if done:
            return env.realized_profit, expected, takes


def price_action(observation):
    fair_price = ANTE / UNITS_PER_ASSET
    best_action, best_edge = PASS, 0.0
    for slot, (price, legal) in enumerate(zip(observation.prices, observation.legal[1:])):
        edge = fair_price - price if slot % 2 else price - fair_price
        if legal and edge > best_edge:
            best_action, best_edge = slot + 1, edge
    return best_action


def mean_interval(results):
    values = np.asarray(results)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, None
    margin = 1.96 * float(values.std(ddof=1)) / np.sqrt(len(values))
    return mean, [mean - margin, mean + margin]


def paired_comparison(policy_profit, baseline_profit):
    mean, interval = mean_interval(np.subtract(policy_profit, baseline_profit))
    return {"mean_difference": mean, "approximate_ci95": interval}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--inventory", action="store_true", help="evaluate the inventory policy without a checkpoint")
    parser.add_argument("--compare-inventory", action="store_true", help="include the inventory policy as a checkpoint baseline")
    parser.add_argument("--horizon", type=int, help="round length for the inventory policy, default 24")
    parser.add_argument("--opponent-url", default=DEFAULT_URL)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--sample-policy", action="store_true", help="sample checkpoint actions instead of taking the mode")
    args = parser.parse_args()
    if args.rounds < 1 or args.seed < 0:
        parser.error("--rounds must be positive and --seed must be nonnegative")
    if (args.checkpoint is not None) == args.inventory:
        parser.error("supply a checkpoint or --inventory")
    if args.inventory and (args.sample_policy or args.compare_inventory):
        parser.error("--sample-policy and --compare-inventory require a checkpoint")
    if args.horizon is not None and (not args.inventory or args.horizon < 1):
        parser.error("--horizon requires --inventory and must be positive")

    torch.set_num_threads(1)
    client = OpponentClient(args.opponent_url)
    configuration = client.configuration()
    opponent = partial(opponent_order, client, configuration)
    torch.manual_seed(args.seed)
    if args.inventory or args.compare_inventory:
        from strategies.inventory_policy import inventory_action

    maker = False
    if args.inventory:
        policy_kind = "inventory"
        policy_action = inventory_action
        policy_env = TradingEnvironment(opponent, horizon=args.horizon or 24, reward_mode="expected")
    else:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        policy_kind = checkpoint["args"].get("algorithm", "ppo")
        maker = checkpoint["args"].get("maker", False)
        if checkpoint["feature_configuration"] != vars(configuration):
            raise ValueError("Opponent feature configuration differs from the training checkpoint")

        policy_env = TradingEnvironment(opponent, horizon=checkpoint["args"]["horizon"], reward_mode="expected")
        initial = policy_env.reset(seed=args.seed)
        device = torch.device("cpu")
        features, legal = learner_inputs([initial], configuration, device, maker)
        if policy_kind == "counterfactual_profit":
            policy = ProfitPolicy(features.shape[1], legal.shape[1], checkpoint["args"]["profit_scale"])
        elif maker:
            policy = MakerActorCritic(features.shape[1], legal.shape[1])
        else:
            policy = ActorCritic(features.shape[1], legal.shape[1])
        policy.load_state_dict(checkpoint["policy"])
        policy.eval()

        def policy_action(observation):
            features, legal = learner_inputs([observation], configuration, device, maker)
            if policy_kind == "counterfactual_profit":
                distribution, _ = policy(features, legal, profit_priors([observation], device))
            else:
                distribution, _ = policy(features, legal)
            if args.sample_policy:
                return distribution.sample().item()
            return distribution.logits.argmax(dim=-1).item()

    random = np.random.default_rng(args.seed)

    def random_action(observation):
        return int(random.choice(np.flatnonzero(observation.legal)))

    policies = {"policy": policy_action, "random": random_action, "pass": lambda _: PASS, "price": price_action}
    if args.compare_inventory:
        policies["inventory"] = inventory_action
    if maker:
        policies["maker"] = lambda observation: maker_inputs(observation)[1]
    profits = {name: [] for name in policies}
    expected_profits = {name: [] for name in policies}
    trade_counts = {name: [] for name in policies}
    with torch.no_grad():
        for seed in range(args.seed, args.seed + args.rounds):
            for name, action in policies.items():
                profit, expected_profit, takes = score_round(policy_env, seed, action)
                profits[name].append(profit)
                expected_profits[name].append(expected_profit)
                trade_counts[name].append(takes)
    comparisons = {
        name: paired_comparison(profits["policy"], profits[name])
        for name in policies if name != "policy"
    }
    expected_comparisons = {
        name: paired_comparison(expected_profits["policy"], expected_profits[name])
        for name in comparisons
    }
    realized_summary = {name: mean_interval(results) for name, results in profits.items()}
    expected_summary = {name: mean_interval(results) for name, results in expected_profits.items()}
    print(json.dumps({
        "rounds": args.rounds,
        "starting_seed": args.seed,
        "policy_kind": "maker_ppo" if maker else policy_kind,
        "policy_action_selection": "sample" if args.sample_policy else "greedy",
        **{f"{name}_mean_profit": mean for name, (mean, _) in realized_summary.items()},
        "mean_expected_profit": {name: mean for name, (mean, _) in expected_summary.items()},
        "realized_profit_ci95": {name: interval for name, (_, interval) in realized_summary.items()},
        "expected_profit_ci95": {name: interval for name, (_, interval) in expected_summary.items()},
        "mean_takes": {name: float(np.mean(results)) for name, results in trade_counts.items()},
        "mean_paired_profit_difference": comparisons["random"]["mean_difference"],
        "paired_comparisons": comparisons,
        "paired_expected_comparisons": expected_comparisons,
    }))


if __name__ == "__main__":
    main()
