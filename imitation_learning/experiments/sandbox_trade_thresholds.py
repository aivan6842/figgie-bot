"""Compare take thresholds and passive quoting against a frozen sandbox opponent."""

import argparse
from dataclasses import replace
from functools import lru_cache, partial
import json
from pathlib import Path

import numpy as np
import torch

from imitation_learning.paths import STRATEGY_ARTIFACTS
from imitation_learning.strategy_rl.environment import SEATS, Order, TradingEnvironment
from imitation_learning.strategy_rl.evaluate import mean_interval, paired_comparison, score_round
from imitation_learning.strategy_rl.features import neural_experiment
from imitation_learning.strategy_rl.observation import PASS, SLOTS, SUITS
from imitation_learning.strategy_rl.server import DEFAULT_CHECKPOINT
from imitation_learning.strategy_rl.train import learner_inputs
from strategies.inventory_policy import _allocations, _expected_pool_share, inventory_edges
from strategies.profit_policy import ProfitPolicy, profit_priors


def margin_action(observation, margin):
    edges = inventory_edges(observation)
    action = max(range(len(edges)), key=edges.__getitem__)
    return action if edges[action] > margin else PASS


@lru_cache(maxsize=32768)
def bounded_payout(owned, own_start, offsets, lower, maker, direction):
    weighted = 0.0
    total = 0
    for weight, holdings in _allocations(own_start, offsets):
        if any(count - offset < minimum for count, offset, minimum in zip(holdings, offsets, lower)):
            continue
        before = (owned, *holdings)
        if direction > 0 and before[maker] == 0:
            continue
        after = list(before)
        after[0] += direction
        after[maker] -= direction
        weighted += weight * (_expected_pool_share(tuple(after)) - _expected_pool_share(before))
        total += weight
    return weighted / (total * len(SUITS)) if total else None


def quote_bound_action(observation):
    """Condition inventory estimates on the units required to post historical asks."""
    net = [[0] * SEATS for _ in SUITS]
    lower = [[0] * SEATS for _ in SUITS]
    for event in observation.prior_actions:
        suit = event.slot // 2
        if event.kind == "quote" and event.slot % 2:
            lower[suit][event.seat] = max(lower[suit][event.seat], 1 - net[suit][event.seat])
        if event.kind == "take":
            buyer, seller = (event.seat, event.maker) if event.slot % 2 else (event.maker, event.seat)
            lower[suit][seller] = max(lower[suit][seller], 1 - net[suit][seller])
            net[suit][buyer] += 1
            net[suit][seller] -= 1

    edges = list(inventory_edges(observation))
    opponents = tuple(seat for seat in range(SEATS) if seat != observation.seat)
    for slot, legal in enumerate(observation.legal[1:]):
        if not legal:
            continue
        suit = slot // 2
        direction = 1 if slot % 2 else -1
        owned = observation.hand[suit]
        payout = bounded_payout(
            owned,
            owned - net[suit][observation.seat],
            tuple(net[suit][seat] for seat in opponents),
            tuple(lower[suit][seat] for seat in opponents),
            1 + opponents.index(observation.owners[slot]),
            direction,
        )
        if payout is not None:
            edges[slot + 1] = payout - direction * observation.prices[slot]
    return max(range(len(edges)), key=edges.__getitem__)


def maker_action(env, observation, take_action, margin, opening_bid=4, opening_ask=10):
    """Take when profitable, otherwise try a passive quote with an estimated edge."""
    action = take_action(observation)
    if action != PASS:
        return action

    opponents = tuple(seat for seat in range(SEATS) if seat != observation.seat)
    totals = [0.0] * SLOTS
    prices = [None] * SLOTS
    for slot in range(SLOTS):
        bid = not slot % 2
        best = observation.prices[slot]
        opposite = observation.prices[slot ^ 1]
        price = best + (1 if bid else -1) if best > 0 else (opening_bid if bid else opening_ask)
        if not 1 <= price <= 99 or (opposite > 0 and (price >= opposite if bid else price <= opposite)):
            continue
        if observation.owners[slot] == observation.seat:
            continue
        prices[slot] = price
    # Taking the opposite side of a hypothetical quote gives the same cash and
    # inventory transfer the learner would receive if an opponent took its quote.
    hypothetical_prices = tuple(prices[slot ^ 1] or -1 for slot in range(SLOTS))
    for opponent in opponents:
        hypothetical = replace(observation, prices=hypothetical_prices, owners=(opponent,) * SLOTS)
        edges = inventory_edges(hypothetical)
        for slot in range(SLOTS):
            totals[slot] += edges[1 + (slot ^ 1)] / len(opponents)
    slot = max(range(SLOTS), key=totals.__getitem__)
    if prices[slot] is not None and totals[slot] > margin:
        # Place one order through the sandbox book; PASS then advances the tick.
        env._quote(observation.seat, slot, prices[slot])
    return PASS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=64)
    parser.add_argument("--seed", type=int, default=72000)
    parser.add_argument("--margins", type=float, nargs="*", default=[1, 2, 4])
    parser.add_argument("--opponent", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--policy", type=Path, default=STRATEGY_ARTIFACTS / "profit-reward-monitor-best.pt")
    parser.add_argument("--quote-bounds", action="store_true")
    parser.add_argument("--maker", action="store_true", help="evaluate passive quote margins 0.5 and 2")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 2 or args.seed < 0 or any(margin < 0 for margin in args.margins):
        parser.error("require at least two rounds, a nonnegative seed and nonnegative margins")
    torch.set_num_threads(1)
    device = torch.device("cpu")
    model, configuration = neural_experiment().load_policy(args.opponent, device=device)

    @lru_cache(maxsize=8192)
    @torch.inference_mode()
    def sample_order(observation, seed):
        local, shared, legal = encode_observation(observation)
        if not legal.any():
            return None
        inputs = [torch.from_numpy(np.expand_dims(values, axis=0)) for values in (local, shared, legal)]
        logits = model(*inputs).masked_fill(~inputs[2], -torch.inf)
        row = logits.softmax(dim=1)[0].numpy().astype(np.float64)
        row /= row.sum()
        action = int(np.random.default_rng(seed).choice(len(row), p=row))
        kind, slot = divmod(action, SLOTS)
        return Order("take" if kind else "quote", slot)

    @lru_cache(maxsize=8192)
    def encode_observation(observation):
        return observation.features(configuration)

    def opponent(observation, rng):
        if not encode_observation(observation)[2].any():
            return None
        return sample_order(observation, rng.getrandbits(64))

    checkpoint = torch.load(args.policy, map_location=device, weights_only=True)
    if checkpoint["feature_configuration"] != vars(configuration):
        raise ValueError("Opponent configuration differs from the strategy checkpoint")
    env = TradingEnvironment(opponent, horizon=checkpoint["args"]["horizon"], reward_mode="expected")
    features, legal = learner_inputs([env.reset(seed=args.seed)], configuration, device)
    policy = ProfitPolicy(features.shape[1], legal.shape[1], checkpoint["args"]["profit_scale"])
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()

    def learned_action(observation):
        features, legal = learner_inputs([observation], configuration, device)
        distribution, _ = policy(features, legal, profit_priors([observation], device))
        return distribution.logits.argmax(dim=-1).item()

    policies = {"inventory": partial(margin_action, margin=0), "learned": learned_action}
    policies.update({f"margin_{margin:g}": partial(margin_action, margin=margin) for margin in args.margins})
    if args.quote_bounds:
        policies["quote_bounds"] = quote_bound_action
    if args.maker:
        for margin in (0.5, 2.0):
            policies[f"maker_{margin:g}"] = partial(
                maker_action, env, take_action=policies["inventory"], margin=margin,
            )
    results = {name: [] for name in policies}
    with torch.inference_mode():
        for seed in range(args.seed, args.seed + args.rounds):
            for name, action in policies.items():
                results[name].append(score_round(env, seed, action))
            sample_order.cache_clear()
            encode_observation.cache_clear()
    inventory = np.asarray(results["inventory"])
    report = {"seed": args.seed, "rounds": args.rounds, "policy": str(args.policy), "results": {}}
    for name, scores in results.items():
        realized, expected, takes = np.asarray(scores).T
        report["results"][name] = {
            "realized": mean_interval(realized),
            "expected": mean_interval(expected),
            "takes": float(takes.mean()),
            "realized_vs_inventory": paired_comparison(realized, inventory[:, 0]),
            "expected_vs_inventory": paired_comparison(expected, inventory[:, 1]),
        }
    output = json.dumps(report, indent=2)
    print(output)
    if args.output:
        args.output.write_text(output + "\n")


if __name__ == "__main__":
    main()
