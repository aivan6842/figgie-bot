"""Evaluate a frozen neural policy on original test games with validation-selected rules."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
from sklearn.metrics import average_precision_score
import torch

from decision_thresholds import hard_metrics, probability_metrics, validation_predictions
from neural import BOOKS, LABELS, SLOTS, load_policy, numeric, stack_numeric

KINDS = ("quote", "take")
TIME_BINS = (15, 30, 60, 120)
TIME_LABELS = ("0–14 s", "15–29 s", "30–59 s", "60–119 s", "120+ s")
SEED = 71025
BOOTSTRAPS = 1000


def heldout_predictions(paths, model, config):
    shards = []
    for table, targets, logits in validation_predictions(paths, model, config):
        book = stack_numeric(table, [f"{slot}_price" for slot in BOOKS], -1)
        best_bid, best_ask = book[:, ::2], book[:, 1::2]
        two_sided = (best_bid > 0) & (best_ask > 0)
        spread = np.where(two_sided, best_ask - best_bid, np.inf).min(axis=1)
        shards.append((
            np.asarray(table["source_game_id"].to_pylist()), targets, logits.numpy(),
            numeric(table, "time_remaining_s", -1), (book > 0).sum(axis=1), spread,
        ))
    if not shards:
        raise ValueError("Test shards contained no original actions")
    return tuple(np.concatenate(parts) for parts in zip(*shards))


def ap_metrics(labels, probabilities):
    by_class = average_precision_score(
        labels[:, None] == np.arange(probabilities.shape[1]), probabilities, average=None,
    )
    return {"macro_ap": float(by_class.mean()), "per_class_ap": by_class.tolist()}


def cluster_intervals(game, samples, columns):
    """Reduce row statistics to source-game sums before resampling games."""
    sums = np.column_stack([
        np.bincount(game, weights=values, minlength=samples.shape[1]) for values in columns
    ])
    return samples @ sums


def interval(values):
    values = values[np.isfinite(values)]
    return np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None


def confusion_intervals(game, samples, labels, choices, classes):
    key = (game * classes + labels) * classes + choices
    counts = np.bincount(key, minlength=samples.shape[1] * classes**2)
    counts = (samples @ counts.reshape(samples.shape[1], -1)).reshape(-1, classes, classes)
    true_positive = counts.diagonal(axis1=1, axis2=2)
    f1 = 2 * true_positive / np.maximum(1, counts.sum(axis=1) + counts.sum(axis=2))
    return {
        "macro_f1": interval(f1.mean(axis=1)),
        "accuracy": interval(true_positive.sum(axis=1) / counts.sum(axis=(1, 2))),
    }


def rate_group(game, samples, rows, actual, probability, rules):
    rates = {
        "observed": actual[rows],
        "expected_sampled": probability[rows],
        **{name: choice[rows] >= SLOTS for name, choice in rules.items()},
    }
    totals = cluster_intervals(game[rows], samples, [np.ones(rows.sum()), *rates.values()])
    with np.errstate(invalid="ignore"):
        sampled_rates = totals[:, 1:] / totals[:, :1]
    return {
        "rows": int(rows.sum()),
        "games": int(np.unique(game[rows]).size),
        **{name: float(values.mean()) for name, values in rates.items()},
        "interval_95": {name: interval(values) for name, values in zip(rates, sampled_rates.T)},
        "sampled_minus_observed_interval_95": interval(sampled_rates[:, 1] - sampled_rates[:, 0]),
    }


def grouped_rates(game, samples, groups, labels, probability, rules):
    return {
        name: rate_group(game, samples, rows, labels >= SLOTS, probability, rules)
        for name, rows in groups.items() if rows.any()
    }


def conditional_metrics(game, samples, rows, labels, logits, choices, kind):
    category_labels = labels[rows] % SLOTS
    local = logits[rows, kind * SLOTS:(kind + 1) * SLOTS]
    log_prob = torch.from_numpy(local).log_softmax(1).numpy()
    nll = -log_prob[np.arange(rows.sum()), category_labels]
    predictions = choices[rows, kind]
    confidence = np.exp(log_prob.max(axis=1))
    correct = predictions == category_labels
    bins = np.minimum((confidence * 10).astype(int), 9)
    error = np.bincount(bins, weights=confidence - correct, minlength=10)
    totals = cluster_intervals(game[rows], samples, [np.ones(rows.sum()), nll])
    cm = hard_metrics(category_labels + kind * SLOTS, predictions + kind * SLOTS)
    return {
        "rows": int(rows.sum()),
        "accuracy": float(correct.mean()),
        "nll": float(nll.mean(dtype=np.float64)),
        "macro_f1": cm[f"{KINDS[kind]}_class_macro_f1"],
        "top_label_ece_10": float(np.abs(error).sum() / rows.sum()),
        **ap_metrics(category_labels, np.exp(log_prob)),
        "interval_95": {
            "nll": interval(totals[:, 1] / totals[:, 0]),
            **confusion_intervals(game[rows], samples, category_labels, predictions, SLOTS),
        },
    }


def evaluate(game_ids, labels, logits, time, book_slots, spread, threshold, offset):
    _, game = np.unique(game_ids, return_inverse=True)
    games = int(game.max()) + 1
    samples = np.random.default_rng(SEED).multinomial(games, np.full(games, 1 / games), BOOTSTRAPS)
    samples = samples.astype(np.float64)
    log_prob = torch.from_numpy(logits).log_softmax(dim=1)
    true_log_prob = log_prob[torch.arange(len(labels)), labels].numpy()
    if not np.isfinite(true_log_prob).all():
        raise ValueError("Observed action has nonfinite log probability")
    probability = log_prob[:, SLOTS:].logsumexp(dim=1).exp().numpy()
    take = labels >= SLOTS
    legal_take_slots = np.isfinite(logits[:, SLOTS:]).sum(axis=1)
    choices = logits.reshape(-1, 2, SLOTS).argmax(axis=2)
    quote_choice, take_choice = choices[:, 0], choices[:, 1] + SLOTS
    margin = logits[:, SLOTS:].max(axis=1) - logits[:, :SLOTS].max(axis=1)
    rules = {
        "argmax": logits.argmax(axis=1),
        "validation_threshold": np.where(probability >= threshold, take_choice, quote_choice),
        "validation_logit_offset": np.where(margin + offset > 0, take_choice, quote_choice),
    }
    base = probability_metrics(labels, probability, true_log_prob)
    base.update(ap_metrics(labels, log_prob.exp().numpy()))
    base["take_ap"] = float(average_precision_score(take, probability))
    base["games"] = games
    base["rates"] = rate_group(game, samples, np.ones(len(labels), dtype=bool), take, probability, rules)
    totals = cluster_intervals(game, samples, [np.ones(len(labels)), -true_log_prob, (probability - take)**2])
    base["interval_95"] = {
        "joint_nll": interval(totals[:, 1] / totals[:, 0]),
        "take_brier": interval(totals[:, 2] / totals[:, 0]),
    }

    conditional = {
        name: conditional_metrics(game, samples, take == bool(kind), labels, logits, choices, kind)
        for kind, name in enumerate(KINDS)
    }
    conditional["take_with_multiple_legal_slots"] = conditional_metrics(
        game, samples, take & (legal_take_slots > 1), labels, logits, choices, 1,
    )
    times = np.digitize(time, TIME_BINS)
    groups = {
        "legal_take_slots": {
            "0": legal_take_slots == 0, "1": legal_take_slots == 1,
            "2": legal_take_slots == 2, "3+": legal_take_slots >= 3,
        },
        "book_slots": {
            "empty": book_slots == 0, "1–2": (book_slots >= 1) & (book_slots <= 2),
            "3–4": (book_slots >= 3) & (book_slots <= 4), "5+": book_slots >= 5,
        },
        "minimum_same_suit_spread": {
            "no_two_sided_suit": ~np.isfinite(spread),
            "1_or_less": spread <= 1, "2–5": (spread > 1) & (spread <= 5),
            "6+": (spread > 5) & np.isfinite(spread),
        },
        "time_remaining": {
            "unknown": time < 0,
            **{name: (time >= 0) & (times == i) for i, name in enumerate(TIME_LABELS)},
        },
        "time_remaining_with_legal_take": {
            name: (time >= 0) & (times == i) & (legal_take_slots > 0) for i, name in enumerate(TIME_LABELS)
        },
    }
    return {
        "joint": base,
        "conditional_on_observed_action_kind": conditional,
        "hard_decisions": {
            name: {
                **hard_metrics(labels, choice),
                "interval_95": confusion_intervals(game, samples, labels, choice, len(LABELS)),
            } for name, choice in rules.items()
        },
        "take_rates_by_state": {
            name: grouped_rates(game, samples, subsets, labels, probability, rules)
            for name, subsets in groups.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("validation_rules", type=Path)
    parser.add_argument("--data", type=Path, default=Path("augmented_data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted((args.data / "test").glob("*.parquet"))
    if not paths:
        parser.error("Expected test Parquet shards")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    checkpoint = args.checkpoint.read_bytes()
    digest = sha256(checkpoint).hexdigest()
    rules = json.loads(args.validation_rules.read_text())
    if digest != rules["checkpoint_sha256"]:
        parser.error("Validation rules must match the frozen checkpoint")
    threshold = rules["take_probability_threshold"]["value"]
    offset = rules["take_logit_offset"]["value"]
    model, config = load_policy(BytesIO(checkpoint))
    predictions = heldout_predictions(paths, model, config)
    results = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest,
        "validation_rules": str(args.validation_rules),
        "take_probability_threshold": threshold,
        "take_logit_offset": offset,
        "data": str(args.data / "test"),
        "variant_id": 0,
        "shards": len(paths),
        "labels": LABELS,
        "bootstrap": {"unit": "source_game_id", "repetitions": BOOTSTRAPS, "seed": SEED},
        **evaluate(*predictions, threshold, offset),
    }
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
