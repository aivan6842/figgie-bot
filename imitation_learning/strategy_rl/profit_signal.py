"""Privileged one-step settlement targets for training in the simulator."""

import numpy as np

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
        holdings = [hand[asset] for hand in env.hands]
        current_payout = expected_seat_payout(holdings, observation.seat)
        for slot, units in ((bid, -1), (ask, 1)):
            if legal[slot + 1]:
                maker = observation.owners[slot]
                after = holdings.copy()
                after[observation.seat] += units
                after[maker] -= units
                payout_delta = expected_seat_payout(after, observation.seat) - current_payout
                deltas[slot + 1] = payout_delta / len(SUITS) - units * observation.prices[slot]
    return deltas
