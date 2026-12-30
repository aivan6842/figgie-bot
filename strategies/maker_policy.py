"""Public-information actions and inventory prior for quote-capable PPO."""

from dataclasses import replace

from imitation_learning.strategy_rl.observation import PASS, SLOTS
from .inventory_policy import inventory_edges

# Quotes occupy three price bands, each in the same slot order as takes.
QUOTE_START = 1 + SLOTS
PRICE_OFFSETS = (0, 1, -1)
ACTION_COUNT = QUOTE_START + len(PRICE_OFFSETS) * SLOTS


def quote_prices(observation, offset=0, opening_bid=4, opening_ask=10):
    reserved = sum(
        price for slot, price in enumerate(observation.prices)
        if slot % 2 == 0 and observation.owners[slot] == observation.seat
    )
    prices = []
    for slot, best in enumerate(observation.prices):
        ask = slot % 2
        opposite = observation.prices[slot ^ 1]
        direction = -1 if ask else 1
        price = (best + direction if best > 0 else opening_ask if ask else opening_bid)
        price += offset * direction
        improves = best < 0 or direction * (price - best) > 0
        uncrossed = opposite < 0 or direction * (price - opposite) < 0
        funded = observation.hand[slot // 2] > 0 if ask else price <= observation.cash - reserved
        eligible = observation.owners[slot] != observation.seat
        prices.append(price if 1 <= price <= 99 and improves and uncrossed and funded and eligible else 0)
    return tuple(prices)


def maker_inputs(observation):
    prices = tuple(price for offset in PRICE_OFFSETS for price in quote_prices(observation, offset))
    take_edges = inventory_edges(observation)
    baseline = max(range(len(take_edges)), key=take_edges.__getitem__)
    if baseline == PASS:
        base = prices[:SLOTS]
        hypothetical_prices = tuple(base[slot ^ 1] or -1 for slot in range(SLOTS))
        totals = [0.0] * SLOTS
        for opponent in range(4):
            if opponent == observation.seat:
                continue
            hypothetical = replace(observation, prices=hypothetical_prices, owners=(opponent,) * SLOTS)
            edges = inventory_edges(hypothetical)
            for slot, price in enumerate(base):
                if price:
                    totals[slot] += edges[1 + (slot ^ 1)]
        slot = max(range(SLOTS), key=totals.__getitem__)
        if totals[slot] > 1.5:
            baseline = QUOTE_START + slot
    return prices, baseline


def apply_quote(env, observation, action):
    band, slot = divmod(action - QUOTE_START, SLOTS)
    if not 0 <= band < len(PRICE_OFFSETS):
        raise ValueError(f"Invalid quote action {action}")
    price = quote_prices(observation, PRICE_OFFSETS[band])[slot]
    if not price:
        raise ValueError(f"Illegal quote action {action}")
    env._quote(observation.seat, slot, price)
    return PASS
