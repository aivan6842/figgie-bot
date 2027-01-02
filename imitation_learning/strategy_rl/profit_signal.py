"""Privileged counterfactual settlement targets for training in the simulator."""

from collections.abc import Sequence
import numpy as np

from strategies.inventory_policy import inventory_action
from .environment import TradingEnvironment, expected_seat_payout
from .observation import Observation, PASS, SLOTS, SUITS


def action_profit_deltas(env: TradingEnvironment, observation: Observation) -> np.ndarray:
    """Score legal actions in chips against passing if the round ended now.

    The observation must describe the current learner decision in env.
    Labels use simulator holdings and ignore reactions and later trades.
    """
    deltas = np.full(SLOTS + 1, -np.inf, dtype=np.float32)
    deltas[PASS] = 0
    legal = observation.legal
    for asset in range(len(SUITS)):
        bid = 2 * asset
        ask = bid + 1
        if not (legal[bid + 1] or legal[ask + 1]):
            continue
        for slot, units in ((bid, -1), (ask, 1)):
            if legal[slot + 1]:
                deltas[slot + 1] = -units * observation.prices[slot]
                if asset != env._target_asset:
                    continue
                holdings = [hand[asset] for hand in env.hands]
                current_payout = expected_seat_payout(holdings, observation.seat)
                maker = observation.owners[slot]
                after = holdings.copy()
                after[observation.seat] += units
                after[maker] -= units
                payout_delta = expected_seat_payout(after, observation.seat) - current_payout
                deltas[slot + 1] += payout_delta
    return deltas


def response_profit_deltas(
    env: TradingEnvironment, observation: Observation, seeds: Sequence[int], steps: int,
) -> np.ndarray:
    """Compare take and pass after opponent responses and inventory-policy follow-ups.

    Each action uses the same rollout seeds as pass. Unfinished branches are
    marked at settlement using the simulator's actual hidden goal.
    """
    deltas = np.full(SLOTS + 1, -np.inf, dtype=np.float32)
    deltas[PASS] = 0
    takes = [action for action, legal in enumerate(observation.legal) if legal and action != PASS]
    if not takes:
        return deltas

    def branch_value(action):
        total = 0.0
        for seed in seeds:
            branch = env.fork_for_rollout(seed)
            choice = action
            for index in range(steps):
                next_observation, reward, done = branch.step(choice)
                if done:
                    total += reward
                    break
                if index + 1 == steps:
                    total += branch._expected_profit()
                    break
                choice = inventory_action(next_observation)
        return total / len(seeds)

    passing = branch_value(PASS)
    for action in takes:
        deltas[action] = branch_value(action) - passing
    return deltas
