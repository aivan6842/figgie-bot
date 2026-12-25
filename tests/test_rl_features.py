from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pyarrow as pa

from imitation_learning.strategy_rl.environment import TradingEnvironment
from imitation_learning.strategy_rl.features import encode, neural_experiment
from imitation_learning.strategy_rl.observation import Event


def reference_table(observation, history, *, transfers_as_takes=False):
    neural = neural_experiment()
    events = observation.prior_actions if history else ()
    own_times = [
        event.time_ms for event in observation.prior_actions
        if event.seat == observation.seat and event.kind != "transfer"
    ]
    last_time = observation.prior_actions[-1].time_ms if observation.prior_actions else None

    def age(time):
        return -1 if time is None else observation.time_ms - time

    current_event = Event(observation.seat, "quote", 0, 0, -1, observation.time_ms)
    rows = (*events, current_event)
    columns = {
        "game_id": ["test"] * len(rows),
        "round_id": [0] * len(rows),
        "seq_id": list(range(len(rows))),
        "bot_id": [
            (observation.seat + 1) % 4 if event.kind == "transfer" and not transfers_as_takes else event.seat
            for event in rows
        ],
        "timestamp_utc": pa.array([event.time_ms for event in rows], type=pa.timestamp("ms")),
        "action_type": [
            "take" if event.kind == "transfer" and transfers_as_takes else event.kind for event in rows
        ],
        "action_suit": [neural.SUITS[event.slot // 2] if event.slot >= 0 else None for event in rows],
        "action_side": [neural.SIDES[event.slot % 2] if event.slot >= 0 else None for event in rows],
        "action_price": [event.price for event in rows],
        "maker_seat_id": [event.maker for event in rows],
        "time_remaining_s": [None] * len(events) + [observation.time_remaining_seconds],
        "cash": [None] * len(events) + [observation.cash],
        "ms_since_prev_bot_action": [None] * len(events) + [age(own_times[-1] if own_times else None)],
        "ms_since_prev_market_event": [None] * len(events) + [age(last_time)],
    }
    for index, suit in enumerate(neural.SUITS):
        columns[f"hand_{suit}"] = [None] * len(events) + [observation.hand[index]]
        columns[f"{suit}_last_fill_price"] = [None] * len(events) + [observation.last_fill_prices[index]]
        columns[f"{suit}_ms_since_last_fill"] = [None] * len(events) + [observation.fill_ages_ms[index]]
    for index, book in enumerate(neural.BOOKS):
        columns[f"{book}_price"] = [None] * len(events) + [observation.prices[index]]
        columns[f"{book}_seat_id"] = [None] * len(events) + [observation.owners[index]]
    return pa.table(columns)


class LiveFeatureTests(TestCase):
    def test_current_observation_matches_offline_feature_row(self):
        names = ("history", "detailed_history", "relative_prices", "spread_mask")
        for values in product((False, True), repeat=len(names)):
            options = dict(zip(names, values))
            with self.subTest(**options):
                self.check_features(options)

    def check_features(self, options):
        neural = neural_experiment()
        configuration = SimpleNamespace(**options)
        for seed in (0, 17):
            env = TradingEnvironment()
            initial = env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            for _ in range(18):
                env.step(int(rng.choice(np.flatnonzero(env._observe(0).legal))))
            observation = env._observe(seed % 4)
            transfer = Event(
                observation.seat, "transfer", 1, 11, (observation.seat + 1) % 4, observation.time_ms,
            )
            with_transfer = replace(observation, prior_actions=(*observation.prior_actions, transfer))
            empty = replace(initial, prior_actions=(), time_remaining_seconds=-1)
            for item in (empty, initial, observation, with_transfer):
                local, shared, legal, _ = neural.state_features(reference_table(item, options["history"]), **options)
                if item is with_transfer and options["history"]:
                    inventory, *_ = neural.state_features(
                        reference_table(item, True, transfers_as_takes=True), **options,
                    )
                    local[-1, :, -12:] = inventory[-1, :, -12:]
                for actual, expected in zip(encode(item, configuration), (local[-1], shared[-1], legal[-1])):
                    np.testing.assert_array_equal(actual, expected)
