"""Test learned and inventory policies under an alternate opponent quote price model."""

import argparse
from functools import lru_cache, partial
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeRegressor

from imitation_learning.experiments.quote_price_gap import quote_rows
from imitation_learning.experiments.sandbox_trade_thresholds import maker_action
from imitation_learning.paths import STRATEGY_ARTIFACTS
from imitation_learning.strategy_rl.environment import Order, TradingEnvironment
from imitation_learning.strategy_rl.evaluate import mean_interval, paired_comparison, score_round
from imitation_learning.strategy_rl.features import neural_experiment
from imitation_learning.strategy_rl.observation import SLOTS
from imitation_learning.strategy_rl.server import DEFAULT_CHECKPOINT
from imitation_learning.strategy_rl.train import learner_inputs
from strategies.inventory_policy import inventory_action
from strategies.maker_policy import maker_inputs
from strategies.profit_policy import MakerActorCritic, ProfitPolicy, profit_priors


def fit_prices(data, seed):
    paths = sorted(data.glob("*.parquet"))
    chosen = np.random.default_rng(seed).choice(len(paths), min(1024, len(paths)), replace=False)
    rows = quote_rows([paths[index] for index in sorted(chosen)])
    train, _ = next(GroupShuffleSplit(test_size=0.2, random_state=seed).split(
        rows, groups=rows["game_id"],
    ))
    columns = ["bid", "ask", "fill", "is_ask", "owned", "round_elapsed_ms"]
    features = rows[columns].fillna(-1).to_numpy(dtype=np.float32)
    return DecisionTreeRegressor(max_depth=8, min_samples_leaf=64, random_state=seed).fit(
        features[train], rows["action_price"].iloc[train],
    )


def fitted_price(model, observation, slot):
    asset = slot // 2
    ask = bool(slot % 2)
    bid_price, ask_price = observation.prices[2 * asset:2 * asset + 2]
    features = [[bid_price, ask_price, observation.last_fill_prices[asset], ask,
                 observation.hand[asset], observation.time_ms]]
    price = int(np.rint(model.predict(features)[0]))
    if ask:
        return max(1, bid_price + 1, min(99, price))
    reserved = sum(
        quote_price for quote_slot, quote_price in enumerate(observation.prices)
        if not quote_slot % 2 and observation.owners[quote_slot] == observation.seat
    )
    ceiling = min(99, observation.cash - reserved, ask_price - 1 if ask_price > 0 else 99)
    return min(ceiling, max(1, price))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("formatted_data"))
    parser.add_argument("--seed", type=int, default=75000)
    parser.add_argument("--rounds", type=int, default=128)
    parser.add_argument("--fit-rounds", type=int, default=0,
                        help="select maker settings on this many rounds before the evaluation seed")
    parser.add_argument("--opponent", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--policy", type=Path, default=STRATEGY_ARTIFACTS / "profit-reward-monitor-best.pt")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 2 or args.seed < 0:
        parser.error("require at least two rounds and a nonnegative seed")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    prices = fit_prices(args.data, 42)
    opponent_model, configuration = neural_experiment().load_policy(args.opponent, device=device)

    @lru_cache(maxsize=8192)
    def encode(observation):
        return observation.features(configuration)

    @lru_cache(maxsize=8192)
    def sample(observation, seed):
        local, shared, legal = encode(observation)
        inputs = [torch.from_numpy(values[None, ...]) for values in (local, shared, legal)]
        logits = opponent_model(*inputs).masked_fill(~inputs[2], -torch.inf)
        weights = logits.softmax(dim=1)[0].numpy().astype(np.float64)
        weights /= weights.sum()
        pick = np.random.default_rng(seed).choice(len(weights), p=weights)
        kind, slot = divmod(int(pick), SLOTS)
        return Order("take" if kind else "quote", slot)

    def default_opponent(observation, rng):
        if not encode(observation)[2].any():
            return None
        return sample(observation, rng.getrandbits(64))

    def fitted_opponent(observation, rng):
        order = default_opponent(observation, rng)
        if order is not None and order.kind == "quote" and observation.prices[order.slot] < 0:
            return Order("quote", order.slot, fitted_price(prices, observation, order.slot))
        return order

    checkpoint = torch.load(args.policy, map_location=device, weights_only=True)
    if checkpoint["feature_configuration"] != vars(configuration):
        raise ValueError("Opponent configuration differs from the strategy checkpoint")
    environments = {
        name: TradingEnvironment(opponent, horizon=checkpoint["args"]["horizon"], reward_mode="expected")
        for name, opponent in (("default", default_opponent), ("fitted_empty_side", fitted_opponent))
    }
    with torch.inference_mode():
        initial = environments["default"].reset(seed=args.seed)
    maker_ppo = checkpoint["args"].get("maker", False)
    features, legal = learner_inputs([initial], configuration, device, maker_ppo)
    if maker_ppo:
        learner = MakerActorCritic(features.shape[1], legal.shape[1])
    else:
        learner = ProfitPolicy(features.shape[1], legal.shape[1], checkpoint["args"]["profit_scale"])
    learner.load_state_dict(checkpoint["policy"])
    learner.eval()

    def learned_action(observation):
        features, legal = learner_inputs([observation], configuration, device, maker_ppo)
        if maker_ppo:
            distribution, _ = learner(features, legal)
        else:
            distribution, _ = learner(features, legal, profit_priors([observation], device))
        return distribution.logits.argmax(dim=-1).item()

    policies = {
        regime: {
            "inventory": inventory_action,
            "learned": learned_action,
            "maker": partial(maker_action, env, take_action=inventory_action, margin=0.5),
        }
        for regime, env in environments.items()
    }
    if maker_ppo:
        if args.fit_rounds:
            parser.error("--fit-rounds is for the heuristic fitting experiment")
        for actions in policies.values():
            actions["maker"] = lambda observation: maker_inputs(observation)[1]
    outcomes = {regime: {name: [] for name in actions} for regime, actions in policies.items()}
    fitting = None
    if args.fit_rounds:
        if args.fit_rounds < 2 or args.fit_rounds > args.seed:
            parser.error("--fit-rounds must be between 2 and --seed")
        settings = [
            (0.5, 4, 10),
            (0.0, 4, 10),
            (1.5, 4, 10),
            (0.5, 3, 11),
            (0.5, 5, 9),
            (0.5, 4, 12),
        ]

        def policy_for(env, setting):
            margin, bid, ask = setting
            return partial(maker_action, env, take_action=inventory_action, margin=margin,
                           opening_bid=bid, opening_ask=ask)

        start = args.seed - args.fit_rounds
        fit_scores = np.empty((args.fit_rounds, len(environments), len(settings)))
        with torch.inference_mode():
            for index, seed in enumerate(range(start, args.seed)):
                for regime_index, env in enumerate(environments.values()):
                    for candidate, setting in enumerate(settings):
                        _, expected, _ = score_round(env, seed, policy_for(env, setting))
                        fit_scores[index, regime_index, candidate] = expected
                sample.cache_clear()
                encode.cache_clear()
                if (index + 1) % 16 == 0:
                    print(f"Fit rounds completed: {index + 1}/{args.fit_rounds}", flush=True)
        gains = (fit_scores - fit_scores[:, :, :1]).mean(axis=0)
        selected = int(gains.min(axis=0).argmax())
        margin, bid, ask = settings[selected]
        print(f"Selected minimum edge {margin:g}, opening bid {bid}, opening ask {ask}", flush=True)
        fitting = {
            "starting_seed": start,
            "rounds": args.fit_rounds,
            "selected": selected,
            "candidates": [
                {"margin": margin, "opening_bid": bid, "opening_ask": ask,
                 "target_averaged_gain": dict(zip(environments, gains[:, index].tolist()))}
                for index, (margin, bid, ask) in enumerate(settings)
            ],
        }
        for regime, env in environments.items():
            policies[regime]["fitted_maker"] = policy_for(env, settings[selected])
            outcomes[regime]["fitted_maker"] = []
    with torch.inference_mode():
        for index, seed in enumerate(range(args.seed, args.seed + args.rounds), start=1):
            for regime, environment in environments.items():
                for name, policy in policies[regime].items():
                    outcomes[regime][name].append(score_round(environment, seed, policy))
            sample.cache_clear()
            encode.cache_clear()
            if args.fit_rounds and index % 32 == 0:
                print(f"Holdout rounds completed: {index}/{args.rounds}", flush=True)

    result = {"seed": args.seed, "rounds": args.rounds, "policy": str(args.policy), "regimes": {}}
    if fitting is not None:
        result["fitting"] = fitting
    for regime, scores in outcomes.items():
        inventory = np.asarray(scores["inventory"])
        result["regimes"][regime] = {}
        for name, score in scores.items():
            values = np.asarray(score)
            result["regimes"][regime][name] = {
                "realized": mean_interval(values[:, 0]),
                "target_averaged": mean_interval(values[:, 1]),
                "takes": float(values[:, 2].mean()),
                "realized_vs_inventory": paired_comparison(values[:, 0], inventory[:, 0]),
                "target_averaged_vs_inventory": paired_comparison(values[:, 1], inventory[:, 1]),
            }
        if maker_ppo:
            baseline = np.asarray(scores["maker"])
            learned = np.asarray(scores["learned"])
            result["regimes"][regime]["learned_vs_maker"] = {
                "realized": paired_comparison(learned[:, 0], baseline[:, 0]),
                "target_averaged": paired_comparison(learned[:, 1], baseline[:, 1]),
            }
        if fitting is not None:
            baseline = np.asarray(scores["maker"])
            fitted = np.asarray(scores["fitted_maker"])
            result["regimes"][regime]["fitted_vs_original_maker"] = {
                "realized": paired_comparison(fitted[:, 0], baseline[:, 0]),
                "target_averaged": paired_comparison(fitted[:, 1], baseline[:, 1]),
            }
    result["fitted_vs_default"] = {
        name: {
            label: paired_comparison(np.asarray(outcomes["fitted_empty_side"][name])[:, index],
                                     np.asarray(outcomes["default"][name])[:, index])
            for index, label in enumerate(("realized", "target_averaged"))
        }
        for name in policies["default"]
    }
    report = json.dumps(result, indent=2)
    print(report)
    if args.output:
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
