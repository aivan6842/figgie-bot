"""Estimate the payoff of available trades from the learner's public history."""

from functools import lru_cache
from math import comb

from imitation_learning.strategy_rl.environment import ANTE, SEATS, UNITS_PER_ASSET, expected_seat_payout
from imitation_learning.strategy_rl.observation import SLOTS, SUITS, Observation

INITIAL_HAND_SIZE = len(SUITS) * UNITS_PER_ASSET // SEATS


@lru_cache(maxsize=8192)
def _allocations(own_start: int, offsets: tuple[int, int, int]):
    """List per-suit allocations consistent with observed inventory transfers."""
    remaining = UNITS_PER_ASSET - own_start
    allocations = []
    for first in range(remaining + 1):
        for second in range(remaining - first + 1):
            initial = (first, second, remaining - first - second)
            current = tuple(count + offset for count, offset in zip(initial, offsets))
            if min(current) < 0 or max(current) > UNITS_PER_ASSET:
                continue
            weight = comb(INITIAL_HAND_SIZE, initial[0])
            weight *= comb(INITIAL_HAND_SIZE, initial[1])
            weight *= comb(INITIAL_HAND_SIZE, initial[2])
            if weight:
                allocations.append((weight, current))
    return tuple(allocations)


@lru_cache(maxsize=8192)
def _expected_pool_share(holdings: tuple[int, ...]) -> float:
    return expected_seat_payout(holdings, 0)


@lru_cache(maxsize=32768)
def _marginal_payout(owned, own_start, offsets, maker_index, direction) -> float | None:
    payout = 0.0
    total_weight = 0
    for weight, opponent_holdings in _allocations(own_start, offsets):
        before = (owned, *opponent_holdings)
        if direction > 0 and before[maker_index] == 0:
            continue
        after = list(before)
        after[0] += direction
        after[maker_index] -= direction
        payout += weight * (_expected_pool_share(tuple(after)) - _expected_pool_share(before))
        total_weight += weight
    # The affected suit is the target with probability 1 / len(SUITS).
    return payout / (total_weight * len(SUITS)) if total_weight else None


def inventory_edges(observation: Observation) -> tuple[float, ...]:
    """Estimate a gain for each legal trade, with pass and illegal trades set to zero."""
    net = [[0] * SEATS for _ in SUITS]
    for event in observation.prior_actions:
        if event.kind == "take":
            buyer, seller = (event.seat, event.maker) if event.slot % 2 else (event.maker, event.seat)
        elif event.kind == "transfer":
            buyer, seller = event.seat, event.maker
        else:
            continue
        if not (0 <= buyer < SEATS and 0 <= seller < SEATS and 0 <= event.slot // 2 < len(SUITS)):
            continue
        net[event.slot // 2][buyer] += 1
        net[event.slot // 2][seller] -= 1

    learner = observation.seat
    other_seats = tuple(seat for seat in range(SEATS) if seat != learner)
    edges = [0.0] * (1 + SLOTS)
    for slot, legal in enumerate(observation.legal[1:]):
        if not legal:
            continue
        suit = slot // 2
        owned = observation.hand[suit]
        own_start = owned - net[suit][learner]
        offsets = tuple(net[suit][seat] for seat in other_seats)
        maker_index = 1 + other_seats.index(observation.owners[slot])
        direction = 1 if slot % 2 else -1
        payout = None
        if 0 <= own_start <= UNITS_PER_ASSET:
            payout = _marginal_payout(owned, own_start, offsets, maker_index, direction)
        if payout is None:
            payout = direction * ANTE / UNITS_PER_ASSET
        edges[slot + 1] = payout - direction * observation.prices[slot]
    return tuple(edges)


def inventory_action(observation: Observation) -> int:
    """Take the quote with the highest estimated gain, or pass."""
    edges = inventory_edges(observation)
    return max(range(len(edges)), key=edges.__getitem__)
