"""Train and evaluate suit-shared tree models for Figgie quote and take actions."""

import argparse
from hashlib import blake2b
import json
from pathlib import Path
import pickle
from time import perf_counter, perf_counter_ns

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
from scipy.special import expit, softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score
from threadpoolctl import threadpool_limits

SUITS = ("spades", "hearts", "clubs", "diamonds")
SLOTS = tuple(f"{suit}_{side}" for suit in SUITS for side in ("bid", "ask"))
BID = np.arange(8) % 2 == 0
PARTNER_SLOTS = np.array([4, 5, 6, 7, 0, 1, 2, 3])
ORDER = ["game_id", "round_id", "seq_id"]
PRICES = [f"{slot}_price" for slot in SLOTS]
OWNERS = [f"{slot}_seat_id" for slot in SLOTS]
HANDS = [f"hand_{suit}" for suit in SUITS]
FILL_PRICES = [f"{suit}_last_fill_price" for suit in SUITS]
FILL_AGE = [f"{suit}_ms_since_last_fill" for suit in SUITS]
TIMING = ["time_remaining_s", "ms_since_prev_bot_action", "ms_since_prev_market_event"]
COLUMNS = [
    *ORDER, *PRICES, *OWNERS, *HANDS, *FILL_PRICES, *FILL_AGE, *TIMING, "cash",
    "bot_id", "timestamp_utc", "action_suit", "action_side", "action_type",
    "action_price", "maker_seat_id", "taker_seat_id",
]
CLASS_NAMES = [f"{kind}/{slot}" for kind in ("quote", "take") for slot in SLOTS]


def shards(root, split):
    return sorted((root / split).glob("*.parquet"))


def original_rows(path, columns):
    dataset = ds.dataset(path, format="parquet")
    return dataset.to_table(
        columns=columns, filter=ds.field("variant_id") == 0, use_threads=False
    ).to_pandas()


def round_rank(game, round_id, seed):
    key = f"{seed}|{game}|{round_id}".encode()
    return blake2b(key, digest_size=8).digest()


def training_rounds(paths, quote_rows, priority_rows, seed):
    ranked = []
    for path in paths:
        keys = original_rows(path, ORDER[:2])
        for (game, round_id), count in keys.groupby(ORDER[:2], sort=False).size().items():
            ranked.append((round_rank(game, round_id, seed), path, game, round_id, count))
    quote_rounds = {}
    all_rounds = {}
    rows = quote_sample_rows = quote_sample_rounds = sample_rounds = 0
    for _, path, game, round_id, count in sorted(ranked):
        key = (game, round_id)
        all_rounds.setdefault(path, set()).add(key)
        rows += count
        sample_rounds += 1
        if quote_sample_rows < quote_rows:
            quote_rounds.setdefault(path, set()).add(key)
            quote_sample_rows += count
            quote_sample_rounds += 1
        if rows >= priority_rows:
            break
    return quote_rounds, all_rounds, quote_sample_rows, rows, quote_sample_rounds, sample_rounds


def prior_count(event, starts):
    cumulative = np.cumsum(np.r_[False, event])
    return cumulative[:-1] - cumulative[starts]


def prior_values(values, event, starts, missing=np.nan):
    event_index = np.maximum.accumulate(np.where(event, np.arange(len(event)), -1))
    previous = np.r_[-1, event_index[:-1]]
    return np.where(previous >= starts, values[previous], missing)


def prior_peak(values, event, starts):
    scale = max(1, np.nanmax(values) + 1)
    offsets = starts * scale
    peaks = np.maximum.accumulate(offsets + np.where(event, values, 0))
    return np.where(np.r_[True, starts[1:] != starts[:-1]], 0, np.r_[0, (peaks - offsets)[:-1]])


def repeat_suits(values):
    return np.repeat(values, 2, axis=1)


def history_features(frame, actor, slot, is_take, hand, price, use_recent):
    """Aggregate only market events preceding each row in its own round."""
    same_round = ~frame[ORDER[:2]].ne(frame[ORDER[:2]].shift()).any(axis=1).to_numpy()
    index = np.arange(len(frame))
    starts = np.maximum.accumulate(np.where(same_round, 0, index))
    recent_start = np.maximum(starts, index - 16)
    timestamps = frame["timestamp_utc"].to_numpy(dtype="datetime64[ms]").astype(np.int64)
    elapsed = (timestamps - timestamps[starts]) / 1000
    action_prices = frame["action_price"].to_numpy(dtype=np.float32)
    maker = frame["maker_seat_id"].fillna(-1).to_numpy(dtype=np.int8)
    taker = frame["taker_seat_id"].fillna(-1).to_numpy(dtype=np.int8)
    buyers = np.where(BID[slot], maker, taker)
    sellers = np.where(BID[slot], taker, maker)
    own_buys, own_sells, own_peak, other_peak = [], [], [], []
    own_count, own_last, all_count, all_last, market_count, fill_count = [], [], [], [], [], []
    quote_prices, latest_improvement, improving_run, recent_quotes, recent_fills = [], [], [], [], []
    for slot_id in range(8):
        quote_event = (slot == slot_id) & ~is_take
        all_count.append(prior_count(quote_event, starts))
        all_last.append(timestamps - prior_values(timestamps, quote_event, starts))
        own_counts = np.zeros(len(frame), dtype=np.int32)
        own_prices = np.zeros(len(frame), dtype=np.float32)
        own_ages = np.full(len(frame), np.nan, dtype=np.float32)
        opponent_peaks = np.zeros(len(frame), dtype=np.float32)
        for seat in range(4):
            own = actor == seat
            quote = quote_event & own
            own_counts[own] = prior_count(quote, starts)[own]
            own_ages[own] = (timestamps - prior_values(timestamps, quote, starts))[own]
            own_prices[own] = prior_peak(action_prices, quote, starts)[own]
            opponent_peaks[own] = prior_peak(action_prices, quote_event & ~own, starts)[own]
        own_count.append(own_counts)
        own_last.append(own_ages)
        own_peak.append(own_prices)
        other_peak.append(opponent_peaks)
        if use_recent:
            previous_quote = prior_values(action_prices, quote_event, starts)
            improvement = (action_prices - previous_quote) * (1 if BID[slot_id] else -1)
            improved = quote_event & (improvement > 0)
            improvement_total = prior_count(improved, starts)
            improvement_break = quote_event & ~improved
            before_break = prior_values(improvement_total, improvement_break, starts, 0)
            quote_prices.append(previous_quote)
            latest_improvement.append(prior_values(improvement, quote_event, starts))
            improving_run.append(improvement_total - before_break)
            recent_quotes.append(prior_count(quote_event, recent_start))

    for suit in range(4):
        trade = is_take & (slot // 2 == suit)
        market_count.append(prior_count(slot // 2 == suit, starts))
        fill_count.append(prior_count(trade, starts))
        if use_recent:
            recent_fills.append(prior_count(trade, recent_start))
        bought = np.zeros(len(frame), dtype=np.int32)
        sold = np.zeros(len(frame), dtype=np.int32)
        for seat in range(4):
            own = actor == seat
            bought[own] = prior_count(trade & (buyers == seat), starts)[own]
            sold[own] = prior_count(trade & (sellers == seat), starts)[own]
        own_buys.append(bought)
        own_sells.append(sold)

    buys, sells = (repeat_suits(np.column_stack(columns)) for columns in (own_buys, own_sells))
    start_hand = hand - buys + sells
    own_bids, other_bids = (
        repeat_suits(np.column_stack(columns)[:, BID]) for columns in (own_peak, other_peak)
    )
    previous_actor = np.r_[-1, actor[:-1]]
    previous_slot = np.r_[-1, slot[:-1]]
    previous_is_take = np.r_[False, is_take[:-1]]
    previous_is_own = same_round & (previous_actor == actor)
    previous_same_suit = same_round[:, None] & (previous_slot[:, None] // 2 == np.arange(8) // 2)
    last_actor_is_take = np.zeros(len(frame), dtype=bool)
    last_actor_time = np.full(len(frame), np.nan)
    last_actor_slot = np.full(len(frame), -1, dtype=np.int8)
    for seat in range(4):
        own = actor == seat
        last_actor_is_take[own] = prior_values(is_take, own, starts, False)[own]
        last_actor_time[own] = (timestamps - prior_values(timestamps, own & is_take, starts))[own]
        if use_recent:
            last_actor_slot[own] = prior_values(slot, own, starts, -1)[own]

    global_features = [
        elapsed, index - starts, prior_count(is_take, starts), previous_is_own,
        same_round & previous_is_take, last_actor_is_take, last_actor_time,
    ]
    candidate_features = [
        buys, sells, start_hand, start_hand - start_hand[:, PARTNER_SLOTS],
        start_hand.max(axis=1)[:, None] - start_hand, own_bids, other_bids,
        price - own_bids, price - other_bids,
        np.column_stack(own_count), np.column_stack(own_last),
        np.column_stack(all_count), np.column_stack(all_last),
        repeat_suits(np.column_stack(market_count)), repeat_suits(np.column_stack(fill_count)),
        previous_same_suit, same_round[:, None] & (previous_slot[:, None] == np.arange(8)),
    ]
    if use_recent:
        last_prices = np.column_stack(quote_prices)
        slot_ids = np.arange(8)
        lagged = np.maximum(starts, index - 8)
        candidate_features.extend((
            last_prices, price - last_prices, price - price[lagged],
            np.column_stack(latest_improvement), np.column_stack(improving_run),
            np.column_stack(recent_quotes), repeat_suits(np.column_stack(recent_fills)),
            last_actor_slot[:, None] == slot_ids,
            last_actor_slot[:, None] == (slot_ids ^ 1),
            last_actor_slot[:, None] == PARTNER_SLOTS,
        ))
    return global_features, candidate_features


def features(frame, use_history, use_recent=False):
    frame = frame.sort_values(ORDER, ignore_index=True)
    slot = pd.Categorical(
        frame["action_suit"].str.cat(frame["action_side"], sep="_"), categories=SLOTS
    ).codes
    is_take = frame["action_type"].eq("take").to_numpy()
    if (slot < 0).any() or not frame["action_type"].isin(("quote", "take")).all():
        raise ValueError("Expected quote and take actions with recognized slots")
    labels = slot + 8 * is_take
    price = frame[PRICES].to_numpy(dtype=np.float32)
    owner = frame[OWNERS].fillna(-1).to_numpy(dtype=np.int8)
    actor = frame["bot_id"].to_numpy(dtype=np.int8)
    hands = frame[HANDS].to_numpy(dtype=np.float32)
    hand = repeat_suits(hands)
    cash = frame["cash"].to_numpy(dtype=np.float32)
    fill = repeat_suits(frame[FILL_PRICES].to_numpy(dtype=np.float32))
    fill_age = repeat_suits(frame[FILL_AGE].to_numpy(dtype=np.float32))
    own_quote = owner == actor[:, None]
    legal = (owner >= 0) & ~own_quote & np.isfinite(price) & np.where(
        BID, hand > 0, cash[:, None] >= price
    )
    opposite = np.arange(8) ^ 1
    signed_price = np.where(BID, price, -price)
    distance = np.where(BID, price - fill, fill - price)
    spread = repeat_suits(price[:, 1::2] - price[:, ::2])
    quote_resources = np.where(BID, cash[:, None] >= 1, hand > 0)
    quote_spread = quote_resources & ~(spread <= 1)

    global_features = [
        *frame[TIMING].to_numpy(dtype=np.float32).T, cash, *np.sort(hands).T,
        own_quote.sum(axis=1), np.isfinite(price).sum(axis=1),
        legal[:, BID].sum(axis=1), legal[:, ~BID].sum(axis=1),
    ]
    for side in (BID, ~BID):
        opportunities = legal[:, side]
        for values in (signed_price, distance, hand):
            valued = np.nan_to_num(values[:, side], nan=-np.inf)
            maximum = np.where(opportunities, valued, -np.inf).max(axis=1)
            global_features.append(np.where(np.isfinite(maximum), maximum, np.nan))

    candidate_features = [
        np.broadcast_to(BID, hand.shape), hand, hand - hand[:, PARTNER_SLOTS],
        hand.max(axis=1)[:, None] - hand, hand.min(axis=1)[:, None] - hand,
        price, price[:, opposite], price[:, PARTNER_SLOTS], price[:, PARTNER_SLOTS ^ 1],
        own_quote, own_quote[:, opposite], legal, legal[:, opposite],
        fill, fill_age, fill[:, PARTNER_SLOTS], spread, distance,
    ]
    if use_history:
        history_global, history_candidate = history_features(
            frame, actor, slot, is_take, hand, price, use_recent
        )
        global_features.extend(history_global)
        candidate_features.extend(history_candidate)
    if use_recent:
        side_best = np.fmax.reduce(price[:, BID], axis=1), np.fmin.reduce(price[:, ~BID], axis=1)
        price_distance = np.where(BID, side_best[0][:, None] - price, price - side_best[1][:, None])
        candidate_features.extend((
            price_distance, fill - fill[:, PARTNER_SLOTS], fill_age - fill_age[:, PARTNER_SLOTS],
            spread - spread[:, PARTNER_SLOTS],
        ))
    candidate_features.extend(
        np.broadcast_to(feature[:, None], price.shape) for feature in global_features
    )
    return (
        np.stack(global_features, axis=1, dtype=np.float32),
        np.stack(candidate_features, axis=2, dtype=np.float32),
        legal,
        labels,
        quote_resources,
        quote_spread,
    )


def train_data(quote_rounds, all_rounds, quote_sample_rows, rows, use_history, use_recent):
    gate_x = gate_y = quote_x = quote_y = None
    gate_rows = quote_rows = 0
    take_blocks, take_labels = [], []
    for path, keys in sorted(all_rounds.items()):
        frame = original_rows(path, COLUMNS)
        frame = frame[pd.MultiIndex.from_frame(frame[ORDER[:2]]).isin(keys)]
        frame = frame.sort_values(ORDER, ignore_index=True)
        current, candidates, legal, targets, _, _ = features(frame, use_history, use_recent)
        if gate_x is None:
            gate_x = np.empty((rows, current.shape[1]), dtype=np.float32)
            gate_y = np.empty(rows, dtype=bool)
            quote_x = np.empty((quote_sample_rows * 8, candidates.shape[2]), dtype=np.float32)
            quote_y = np.empty(quote_sample_rows * 8, dtype=bool)
        is_take = targets >= 8
        has_take = legal.any(axis=1)
        if (is_take & ~legal[np.arange(len(legal)), targets % 8]).any():
            raise ValueError(f"Found illegal take targets in {path}")
        truth = targets[:, None] % 8 == np.arange(8)
        gate_batch_rows = int(has_take.sum())
        gate_x[gate_rows:gate_rows + gate_batch_rows] = current[has_take]
        gate_y[gate_rows:gate_rows + gate_batch_rows] = is_take[has_take]
        gate_rows += gate_batch_rows
        take_mask = (is_take & (legal.sum(axis=1) > 1))[:, None] & legal
        take_blocks.append(candidates[take_mask])
        take_labels.append(truth[take_mask])
        if path in quote_rounds:
            use_quote = ~is_take & pd.MultiIndex.from_frame(frame[ORDER[:2]]).isin(quote_rounds[path])
            quote_batch_rows = int(use_quote.sum()) * 8
            quote_x[quote_rows:quote_rows + quote_batch_rows] = candidates[use_quote].reshape(
                -1, candidates.shape[2]
            )
            quote_y[quote_rows:quote_rows + quote_batch_rows] = truth[use_quote].ravel()
            quote_rows += quote_batch_rows
    return {
        "gate": (gate_x[:gate_rows], gate_y[:gate_rows]),
        "take_candidates": (np.concatenate(take_blocks), np.concatenate(take_labels)),
        "quote_candidates": (quote_x[:quote_rows], quote_y[:quote_rows]),
    }


def classifier(args):
    return HistGradientBoostingClassifier(
        max_iter=args.iterations, max_leaf_nodes=args.leaves, learning_rate=0.12,
        max_bins=63, min_samples_leaf=25, l2_regularization=1.0,
        early_stopping=False, random_state=args.seed,
    )


def fit_models(data, args):
    model_quote = classifier(args).fit(*data.pop("quote_candidates"))
    model_take = classifier(args).fit(*data.pop("take_candidates"))
    gate = classifier(args).fit(*data.pop("gate"))
    return gate, model_quote, model_take


def predict(models, data):
    current, candidates, legal, _, _, _ = data
    gate, quote, take = models
    take_probability = expit(gate.decision_function(current))
    take_probability[~legal.any(axis=1)] = 0
    quote_scores = quote.decision_function(candidates.reshape(-1, candidates.shape[-1]))
    quote_probs = softmax(quote_scores.reshape(-1, 8), axis=1)
    take_probs = legal.astype(np.float64)
    multiple = legal.sum(axis=1) > 1
    if multiple.any():
        mask = legal[multiple]
        take_scores = np.full(mask.shape, -np.inf)
        take_scores[mask] = take.decision_function(candidates[multiple][mask])
        take_probs[multiple] = softmax(take_scores, axis=1)
    return quote_probs, take_probs, take_probability


def joint_probabilities(quote, take, take_prob):
    return np.column_stack((
        quote * (1 - take_prob[:, None]),
        take * take_prob[:, None],
    ))


def apply_quote_mask(quote, take, take_prob, mask):
    empty = ~mask.any(axis=1)
    force_take = empty & take.any(axis=1)
    take_prob = np.where(force_take, 1, take_prob)
    # Keep a defined conditional quote distribution when the gate forces a take.
    quote = quote * (mask | empty[:, None])
    quote /= quote.sum(axis=1, keepdims=True)
    return quote, take_prob, empty


def measure_latency(models, path, use_history, use_recent, seed):
    """Time one CPU decision on precomputed features with one thread."""
    data = features(original_rows(path, COLUMNS), use_history, use_recent)
    sample = np.random.default_rng(seed).choice(len(data[0]), min(256, len(data[0])), replace=False)
    with threadpool_limits(limits=1):
        for row in sample[:16]:
            batch = tuple(column[row:row + 1] for column in data)
            joint_probabilities(*predict(models, batch))
        durations = []
        for row in sample:
            batch = tuple(column[row:row + 1] for column in data)
            start = perf_counter_ns()
            joint_probabilities(*predict(models, batch))
            durations.append((perf_counter_ns() - start) / 1_000_000)
    return {
        "single_decision_median_ms": float(np.median(durations)),
        "single_decision_p95_ms": float(np.percentile(durations, 95)),
        "timed_decisions": len(durations),
        "threads": 1,
        "includes_features": False,
    }


class ValidationMetrics:
    def __init__(self):
        self.predictions = []
        self.take_scores = []
        self.conditional_counts = np.zeros((2, 3), dtype=np.float64)
        self.nll = 0.0
        self.zero_probability = 0
        self.empty_quote_mask = 0

    def update(self, target, quote, take, take_prob, quote_mask=None):
        if quote_mask is not None:
            quote, take_prob, empty = apply_quote_mask(quote, take, take_prob, quote_mask)
            self.empty_quote_mask += int(empty.sum())
        joint = joint_probabilities(quote, take, take_prob)
        true_p = joint[np.arange(len(target)), target]
        self.predictions.append(joint.argmax(axis=1))
        self.take_scores.append(take_prob)
        self.zero_probability += int(np.count_nonzero(true_p == 0))
        with np.errstate(divide="ignore"):
            self.nll -= np.log(true_p).sum()
            for kind, probs in enumerate((quote, take)):
                rows = target // 8 == kind
                slots = target[rows] % 8
                assigned = probs[rows, slots]
                correct = (probs[rows].argmax(axis=1) == slots).sum()
                self.conditional_counts[kind] += [rows.sum(), correct, -np.log(assigned).sum()]

    def summarize(self, target, single_legal_take):
        pred, score = map(np.concatenate, (self.predictions, self.take_scores))
        counts = self.conditional_counts
        per_action_f1 = f1_score(target, pred, average=None, labels=np.arange(16), zero_division=0)
        return {
            "validation_rows": len(target),
            "validation_take_rows": int(counts[1, 0]),
            "accuracy": float((target == pred).mean()),
            "macro_f1": float(per_action_f1.mean()),
            "joint_nll": self.nll / len(target) if np.isfinite(self.nll) else None,
            "take_ap": average_precision_score(target >= 8, score),
            "quote_accuracy": counts[0, 1] / counts[0, 0],
            "quote_nll": counts[0, 2] / counts[0, 0] if np.isfinite(counts[0, 2]) else None,
            "take_accuracy": counts[1, 1] / counts[1, 0],
            "take_nll": counts[1, 2] / counts[1, 0],
            "single_legal_take_rate": single_legal_take / counts[1, 0],
            "zero_probability_targets": self.zero_probability,
            "empty_quote_mask_rows": self.empty_quote_mask,
            "per_action_f1": dict(zip(CLASS_NAMES, per_action_f1)),
        }


def evaluate(models, paths, use_history, use_recent, compare_quote_masks, prediction_path):
    labels = []
    single_legal_take = 0
    baseline = ValidationMetrics()
    resource_mask = ValidationMetrics()
    spread_mask = ValidationMetrics()
    prediction_parts = {}
    for path in paths:
        frame = original_rows(path, COLUMNS)
        data = features(frame, use_history, use_recent)
        _, _, legal, target, resources, spread = data
        quote, take, take_prob = predict(models, data)
        labels.append(target)
        baseline.update(target, quote, take, take_prob)
        if compare_quote_masks:
            resource_mask.update(target, quote, take, take_prob, quote_mask=resources)
            spread_mask.update(target, quote, take, take_prob, quote_mask=spread)
        if prediction_path is not None:
            ordered = frame.sort_values(ORDER)
            masked_quote, masked_gate, _ = apply_quote_mask(quote, take, take_prob, spread)
            arrays = {
                "game_id": ordered["game_id"].to_numpy(dtype=str),
                "round_id": ordered["round_id"].to_numpy(dtype=np.int64),
                "seq_id": ordered["seq_id"].to_numpy(dtype=np.int64),
                "target": target,
                "quote_probs": masked_quote.astype(np.float32),
                "quote_probs_unmasked": quote.astype(np.float32),
                "take_probs": take.astype(np.float32),
                "take_probability": masked_gate.astype(np.float32),
                "take_probability_unmasked": take_prob.astype(np.float32),
            }
            for name, array in arrays.items():
                prediction_parts.setdefault(name, []).append(array)
        single_legal_take += ((target >= 8) & (legal.sum(axis=1) == 1)).sum()
    if baseline.zero_probability:
        raise ValueError(f"Found {baseline.zero_probability} zero-probability targets")
    targets = np.concatenate(labels)
    metrics = baseline.summarize(targets, single_legal_take)
    if compare_quote_masks:
        metrics["posthoc_quote_masks"] = {
            "resources": resource_mask.summarize(targets, single_legal_take),
            "resources_and_spread": spread_mask.summarize(targets, single_legal_take),
        }
    if prediction_path is not None:
        arrays = {key: np.concatenate(parts) for key, parts in prediction_parts.items()}
        np.savez_compressed(prediction_path, **arrays)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("augmented_data"))
    parser.add_argument("--train-rows", type=int, default=15_000)
    parser.add_argument("--gate-take-train-rows", type=int)
    parser.add_argument("--validation-shards", type=int)
    parser.add_argument("--mode", choices=("snapshot", "history", "recent"), required=True)
    parser.add_argument("--compare-quote-masks", action="store_true")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--leaves", type=int, default=31)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-output", type=Path)
    parser.add_argument("--validation-predictions", type=Path)
    args = parser.parse_args()
    pa.set_cpu_count(args.threads)
    started = perf_counter()
    training = shards(args.data, "train")
    validation = shards(args.data, "validation")[:args.validation_shards]
    priority_rows = args.train_rows if args.gate_take_train_rows is None else args.gate_take_train_rows
    if not training or not validation or args.train_rows < 1 or priority_rows < args.train_rows:
        parser.error(
            "Provide train and validation shards and a positive row target. "
            "The gate/take row target must be at least the quote row target."
        )
    use_history = args.mode != "snapshot"
    use_recent = args.mode == "recent"
    with threadpool_limits(limits=args.threads):
        selection = training_rounds(training, args.train_rows, priority_rows, args.seed)
        quote_rounds, all_rounds, quote_rows, rows, quote_count, round_count = selection
        print(
            f"Quote sample: {quote_rows:,} original actions / {quote_count:,} rounds. "
            f"Gate and take sample: {rows:,} original actions / {round_count:,} rounds.",
            flush=True,
        )
        data = train_data(quote_rounds, all_rounds, quote_rows, rows, use_history, use_recent)
        fitted_examples = {head: len(labels) for head, (_, labels) in data.items()}
        prepared = perf_counter()
        models = fit_models(data, args)
        fitted = perf_counter()
        del data
        print(f"Prepared in {prepared - started:.1f}s and fit in {fitted - prepared:.1f}s", flush=True)
        metrics = evaluate(
            models, validation, use_history, use_recent,
            args.compare_quote_masks, args.validation_predictions,
        )
        metrics["latency"] = measure_latency(models, validation[0], use_history, use_recent, args.seed)
        metrics["model_size_bytes"] = len(pickle.dumps(models, protocol=pickle.HIGHEST_PROTOCOL))
        if args.model_output is not None:
            model_bundle = {
                "models": models, "mode": args.mode, "slots": SLOTS, "class_names": CLASS_NAMES,
            }
            with args.model_output.open("wb") as output:
                pickle.dump(model_bundle, output, protocol=pickle.HIGHEST_PROTOCOL)
    metrics.update(
        train_rows=rows, train_rounds=round_count, validation_shards=len(validation),
        quote_train_rows=quote_rows, quote_train_rounds=quote_count,
        fitted_examples=fitted_examples,
        preparation_seconds=prepared - started, fit_seconds=fitted - prepared,
        wall_seconds=perf_counter() - started,
        settings={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    )
    rendered = json.dumps(metrics, indent=2)
    args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
