"""Translate live observations to the frozen imitation checkpoint's inputs."""

import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = REPO_ROOT / "imitation-learning" / "experiments"


@lru_cache(maxsize=1)
def neural_experiment():
    spec = importlib.util.spec_from_file_location("figgie_imitation_neural", EXPERIMENTS / "neural.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def history_features(observation, detailed, elapsed_feature):
    """Summarize only the strictly prior events for the current snapshot."""
    shape = (4, 2, 4)
    recent_counts = np.zeros(shape, dtype=np.int32)
    counts = np.zeros_like(recent_counts)
    quote_ages = np.full(shape, -1, dtype=np.int64)
    prices = np.zeros_like(counts)
    peaks = np.zeros_like(counts)
    buys = np.zeros((4, 4), dtype=np.int32)
    sells = np.zeros_like(buys)

    last_quotes = [[None, None] for _ in range(4)]
    previous_quotes = [[None, None] for _ in range(4)]
    last_takes = [[None, None] for _ in range(4)]
    own_events = []
    now = observation.time_ms
    seat = observation.seat
    recent_start = len(observation.prior_actions) - 16

    for index, event in enumerate(observation.prior_actions):
        suit, side = divmod(event.slot, 2)
        actor = (event.seat - seat) % 4
        if detailed and actor == 0 and event.kind != "transfer":
            own_events.append(event)
        if event.slot < 0:
            continue
        if event.kind == "quote":
            position = suit, side, actor
            counts[position] += 1
            if index >= recent_start:
                recent_counts[position] += 1
            quote_ages[position] = now - event.time_ms
            prices[position] = event.price
            peaks[position] = max(peaks[position], event.price)
            if detailed:
                last = last_quotes[suit][side]
                previous_quotes[suit][side] = last
                last_quotes[suit][side] = event
        elif event.kind in ("take", "transfer"):
            buyer, seller = (event.seat, event.maker) if side else (event.maker, event.seat)
            if 0 <= buyer < 4:
                buys[suit, (buyer - seat) % 4] += 1
            if 0 <= seller < 4:
                sells[suit, (seller - seat) % 4] += 1
            if detailed and event.kind == "take":
                last_takes[suit][side] = event

    columns = []
    for side in range(2):
        columns.extend((
            np.log1p(recent_counts[:, side]), np.log1p(counts[:, side]) / 2,
            elapsed_feature(quote_ages[:, side]), np.log1p(prices[:, side]), np.log1p(peaks[:, side]),
        ))
        if detailed:
            quotes = [row[side] for row in last_quotes]
            previous = [row[side] for row in previous_quotes]
            takes = [row[side] for row in last_takes]
            columns.extend((
                elapsed_feature(np.array([now - event.time_ms if event else -1 for event in quotes])),
                elapsed_feature(np.array([now - event.time_ms if event else -1 for event in takes])),
                np.array([
                    quote.price - prior.price if quote and prior else 0
                    for quote, prior in zip(quotes, previous)
                ]) / 10,
                np.array([
                    event.price - own_price if event else 0
                    for event, own_price in zip(quotes, prices[:, side, 0])
                ]) / 10,
            ))
    if detailed:
        own_recent = list(reversed(own_events[-4:]))
        own_recent.extend([None] * (4 - len(own_recent)))
        suits = np.arange(4)
        labels = np.arange(4)
        for event in own_recent:
            suit, side = divmod(event.slot, 2) if event else (-1, 0)
            valid = suits == suit
            kind = {"quote": 0, "take": 1}.get(event.kind, -1) if event else -1
            price = max(0, event.price) if event else 0
            age = now - event.time_ms if event else -1
            columns.extend((
                valid[:, None] & (labels == 2 * kind + side),
                np.where(valid, np.log1p(price), 0),
                elapsed_feature(np.where(valid, age, -1)),
            ))
    columns.extend((np.log1p(buys), np.log1p(sells), (buys - sells) / 5))
    return np.column_stack(columns).astype(np.float32)


def encode(observation, configuration):
    """Return one (local, shared, legal) input with strictly pre-action history."""
    neural = neural_experiment()
    last_own_time = next(
        (event.time_ms for event in reversed(observation.prior_actions)
         if event.kind != "transfer" and event.seat == observation.seat),
        None,
    )
    last_market_time = observation.prior_actions[-1].time_ms if observation.prior_actions else None

    def age(previous_time):
        return observation.time_ms - previous_time if previous_time is not None else -1

    local, shared, legal = neural.snapshot_features(
        np.array([observation.seat], dtype=np.int32),
        np.asarray([observation.hand], dtype=np.int32),
        np.array([observation.cash], dtype=np.int32),
        np.asarray(observation.prices, dtype=np.int32).reshape(1, 4, 2),
        np.asarray(observation.owners, dtype=np.int32).reshape(1, 4, 2),
        np.asarray([observation.last_fill_prices], dtype=np.int32),
        np.asarray([observation.fill_ages_ms], dtype=np.int32),
        np.array([observation.time_remaining_seconds], dtype=np.int32),
        np.array([age(last_own_time)], dtype=np.int32),
        np.array([age(last_market_time)], dtype=np.int32),
        relative_prices=configuration.relative_prices,
        spread_mask=getattr(configuration, "spread_mask", False),
        history_features=(
            history_features(
                observation, getattr(configuration, "detailed_history", False), neural.elapsed_feature,
            )[None] if configuration.history else None
        ),
    )
    return local[0].astype(np.float32), shared[0].astype(np.float32), legal[0]
