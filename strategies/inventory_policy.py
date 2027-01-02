"""Estimate the payoff of trades using only the learner's hand and public transfers."""

from functools import lru_cache
from itertools import permutations
from math import comb, prod

from imitation_learning.strategy_rl.environment import (
    INITIAL_HAND_SIZE, PARTNER_SUIT, SEATS, SUIT_COUNTS, expected_seat_payout,
)
from imitation_learning.strategy_rl.observation import SLOTS, SUITS, Observation


DECKS = tuple(sorted(set(permutations(SUIT_COUNTS))))
GOAL_SIZES = (8, 10)


@lru_cache(maxsize=8192)
def _allocations(remaining, minimum):
    """Hypergeometric counts for one suit across the other three starting hands."""
    allocations = []
    for first in range(minimum[0], remaining + 1):
        for second in range(minimum[1], remaining - first - minimum[2] + 1):
            initial = (first, second, remaining - first - second)
            weight = prod(comb(INITIAL_HAND_SIZE, count) for count in initial)
            if weight:
                allocations.append((weight, initial))
    return tuple(allocations)


@lru_cache(maxsize=8192)
def _feasible_fraction(remaining, minimum):
    if not any(minimum):
        return 1.0
    possible = sum(weight for weight, _ in _allocations(remaining, minimum))
    return possible / comb((SEATS - 1) * INITIAL_HAND_SIZE, remaining)


@lru_cache(maxsize=16384)
def _goal_weights(start, minimum):
    """Joint probabilities of goal suit and goal size.

    The initial hand likelihood is exact. Approximate the extra evidence from
    public sales by treating opponents' minimum holdings independently across suits.
    """
    weights = [[0.0, 0.0] for _ in SUITS]
    for deck in DECKS:
        weight = 1.0
        for total, owned, bounds in zip(deck, start, minimum):
            if not 0 <= owned <= total:
                weight = 0.0
                break
            weight *= comb(total, owned) * _feasible_fraction(total - owned, bounds)
        goal = PARTNER_SUIT[deck.index(12)]
        weights[goal][GOAL_SIZES.index(deck[goal])] += weight
    normalizer = sum(map(sum, weights))
    if not normalizer:
        raise ValueError("Trade history is inconsistent with every possible deal")
    return tuple((small / normalizer, large / normalizer) for small, large in weights)


@lru_cache(maxsize=32768)
def _marginal_payout(remaining, owned, offsets, minimum, maker_index, direction):
    """Average change in goal payout over feasible allocations for this suit."""
    payout = 0.0
    total_weight = 0
    for weight, initial in _allocations(remaining, minimum):
        before = (owned, *(count + offset for count, offset in zip(initial, offsets)))
        if direction > 0 and before[maker_index] == 0:
            continue
        after = list(before)
        after[0] += direction
        after[maker_index] -= direction
        payout += weight * (expected_seat_payout(after, 0) - expected_seat_payout(before, 0))
        total_weight += weight
    return payout / total_weight if total_weight else 0.0


def _inventory(observation, *, include_asks=False):
    """Undo transfers and track each opponent's maximum cumulative net sales."""
    net = [[0] * SEATS for _ in SUITS]
    bounds = [[0] * SEATS for _ in SUITS]
    for event in observation.prior_actions:
        if include_asks and event.kind == "quote" and event.slot % 2:
            suit = event.slot // 2
            bounds[suit][event.seat] = max(bounds[suit][event.seat], 1 - net[suit][event.seat])
        if event.kind not in ("take", "transfer"):
            continue
        buyer, seller = (event.seat, event.maker) if event.slot % 2 else (event.maker, event.seat)
        suit = event.slot // 2
        if not (0 <= buyer < SEATS and 0 <= seller < SEATS and 0 <= suit < len(SUITS)):
            continue
        net[suit][buyer] += 1
        net[suit][seller] -= 1
        bounds[suit][seller] = max(bounds[suit][seller], -net[suit][seller])

    learner = observation.seat
    others = tuple(seat for seat in range(SEATS) if seat != learner)
    start = tuple(owned - change[learner] for owned, change in zip(observation.hand, net))
    minimum = tuple(tuple(row[seat] for seat in others) for row in bounds)
    offsets = tuple(tuple(row[seat] for seat in others) for row in net)
    return start, offsets, minimum, others


def goal_probabilities(observation: Observation) -> tuple[float, ...]:
    """Public estimate in the same suit order as the policy's action slots."""
    start, _, minimum, _ = _inventory(observation)
    return tuple(map(sum, _goal_weights(start, minimum)))


def inventory_edges(observation: Observation, *, include_asks=False) -> tuple[float, ...]:
    """Estimate a gain for each legal trade, with pass and illegal trades set to zero."""
    start, offsets, minimum, others = _inventory(observation, include_asks=include_asks)
    weights = _goal_weights(start, minimum)
    edges = [0.0] * (1 + SLOTS)
    for slot, legal in enumerate(observation.legal[1:]):
        if not legal:
            continue
        suit = slot // 2
        maker_index = 1 + others.index(observation.owners[slot])
        direction = 1 if slot % 2 else -1
        payout = sum(
            probability * _marginal_payout(
                total - start[suit], observation.hand[suit], offsets[suit],
                minimum[suit], maker_index, direction,
            )
            for probability, total in zip(weights[suit], GOAL_SIZES) if probability
        )
        edges[slot + 1] = payout - direction * observation.prices[slot]
    return tuple(edges)


def inventory_action(observation: Observation) -> int:
    """Take the quote with the highest estimated gain, or pass."""
    edges = inventory_edges(observation)
    return max(range(len(edges)), key=edges.__getitem__)
