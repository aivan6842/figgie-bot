"""Evaluate deterministic quote/take rules without changing sampling probabilities."""

import argparse
from hashlib import blake2b, sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from neural import COLUMNS, KINDS, LABELS, SLOTS, category, load_policy, state_features

TAKE_THRESHOLDS = np.arange(2, 52, 2) / 100
TAKE_LOGIT_OFFSETS = np.arange(-4, 25) / 8


def validation_predictions(paths, model, config):
    with torch.inference_mode():
        for path in paths:
            table = pq.read_table(
                path, columns=[*COLUMNS, "source_game_id"], filters=[("variant_id", "=", 0)], use_threads=False,
            )
            if not len(table):
                continue
            if config.history:
                order = pc.sort_indices(table, sort_keys=[
                    ("game_id", "ascending"), ("round_id", "ascending"), ("seq_id", "ascending"),
                ])
                table = table.take(order)
            local, shared, legal, targets = state_features(
                table, history=config.history, relative_prices=config.relative_prices,
                spread_mask=config.spread_mask, detailed_history=getattr(config, "detailed_history", False),
            )
            if len(targets) != len(table) or (category(table, "action_type", KINDS) < 0).any():
                raise ValueError(f"Unrecognized action in {path}")
            logits = []
            for start in range(0, len(table), 2048):
                batch = slice(start, start + 2048)
                inputs = (torch.from_numpy(array[batch]) for array in (local, shared, legal))
                logits.append(model(*inputs))
            yield table, targets, torch.cat(logits)


def predict(paths, model, config):
    outputs = []
    for table, targets, logits in validation_predictions(paths, model, config):
        scores = logits.log_softmax(dim=1)
        true_log_prob = scores.gather(1, torch.from_numpy(targets[:, None])).flatten()
        if not torch.isfinite(true_log_prob).all():
            raise ValueError("Observed action has nonfinite log probability")
        quote_value, quote_slot = logits[:, :SLOTS].max(dim=1)
        take_value, take_slot = logits[:, SLOTS:].max(dim=1)
        take_probability = scores[:, SLOTS:].logsumexp(dim=1).exp()
        results = (quote_slot, take_slot + SLOTS, take_value - quote_value, take_probability, true_log_prob)
        outputs.append((np.asarray(table["source_game_id"].to_pylist()), targets,
                        *(array.numpy() for array in results)))
    return tuple(np.concatenate(parts) for parts in zip(*outputs))


def hard_metrics(labels, choices):
    classes = len(LABELS)
    confusion = np.bincount(labels * classes + choices, minlength=classes**2).reshape(classes, classes)
    actual = confusion.sum(axis=1)
    selected = confusion.sum(axis=0)
    true_positive = confusion.diagonal()
    per_class_f1 = 2 * true_positive / np.maximum(1, actual + selected)
    take_true_positive = confusion[SLOTS:, SLOTS:].sum()
    return {
        "macro_f1": per_class_f1.mean().item(),
        "take_class_macro_f1": per_class_f1[SLOTS:].mean().item(),
        "quote_class_macro_f1": per_class_f1[:SLOTS].mean().item(),
        "joint_accuracy": true_positive.sum().item() / len(labels),
        "take_precision": take_true_positive.item() / max(1, selected[SLOTS:].sum().item()),
        "take_recall": take_true_positive.item() / max(1, actual[SLOTS:].sum().item()),
        "predicted_take_rate": selected[SLOTS:].sum().item() / len(labels),
    }


def probability_metrics(labels, take_probability, true_log_prob):
    take = labels >= SLOTS
    bin_id = np.clip((take_probability * 10).astype(np.int32), 0, 9)
    count = np.bincount(bin_id, minlength=10)
    predicted = np.bincount(bin_id, weights=take_probability, minlength=10)
    actual = np.bincount(bin_id, weights=take, minlength=10)
    return {
        "rows": len(labels),
        "take_rows": int(take.sum()),
        "actual_take_rate": take.mean().item(),
        "expected_sampled_take_rate": take_probability.mean(dtype=np.float64).item(),
        "joint_nll": -true_log_prob.mean(dtype=np.float64).item(),
        "take_brier": np.mean((take_probability - take) ** 2, dtype=np.float64).item(),
        "take_ece_10": np.abs(predicted - actual).sum().item() / len(labels),
        "take_reliability": [
            {"bin_lower": i / 10, "rows": int(count[i]),
             "mean_predicted": float(predicted[i] / count[i]), "observed": float(actual[i] / count[i])}
            for i in np.flatnonzero(count)
        ],
    }


def compare(games, labels, quote, take, margin, probability, true_log_prob):
    game_ids, game_rows = np.unique(games, return_inverse=True)
    order = sorted(range(len(game_ids)), key=lambda i: blake2b(game_ids[i].encode(), digest_size=8).digest())
    midpoint = len(order) // 2
    tuning = np.isin(game_rows, order[:midpoint])
    assessment = ~tuning
    if not tuning.any() or not assessment.any():
        raise ValueError("Decision comparison needs at least two source games")

    def threshold_choice(threshold, rows):
        return np.where(probability[rows] >= threshold, take[rows], quote[rows])

    def offset_choice(offset, rows):
        # Quote comes first in the joint class order and wins ties.
        return np.where(margin[rows] + offset > 0, take[rows], quote[rows])

    results = {}
    for name, grid, choose in (
        ("take_probability_threshold", TAKE_THRESHOLDS, threshold_choice),
        ("take_logit_offset", TAKE_LOGIT_OFFSETS, offset_choice),
    ):
        best = max(grid, key=lambda v: hard_metrics(labels[tuning], choose(v, tuning))["macro_f1"])
        results[name] = {
            "value": float(best),
            "tuning": hard_metrics(labels[tuning], choose(best, tuning)),
            "assessment": hard_metrics(labels[assessment], choose(best, assessment)),
        }
    for name, rows, count in (
        ("tuning", tuning, midpoint), ("assessment", assessment, len(game_ids) - midpoint),
    ):
        results[name] = {
            "games": count,
            **probability_metrics(labels[rows], probability[rows], true_log_prob[rows]),
            "argmax": hard_metrics(labels[rows], offset_choice(0, rows)),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("augmented_data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted((args.data / "validation").glob("*.parquet"))
    if not paths:
        parser.error("Expected validation Parquet shards")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    checkpoint = args.checkpoint.read_bytes()
    model, config = load_policy(BytesIO(checkpoint))
    results = compare(*predict(paths, model, config))
    results["checkpoint"] = str(args.checkpoint)
    results["checkpoint_sha256"] = sha256(checkpoint).hexdigest()
    results["search"] = {
        "objective": "joint 16-class macro F1 on the tuning games",
        "take_probability_thresholds": TAKE_THRESHOLDS.tolist(),
        "take_logit_offsets": TAKE_LOGIT_OFFSETS.tolist(),
    }
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for name in ("argmax", "take_probability_threshold", "take_logit_offset"):
        metrics = results["assessment"]["argmax"] if name == "argmax" else results[name]["assessment"]
        print(f"{name} | macro F1 {metrics['macro_f1']:.5f} | take precision {metrics['take_precision']:.5f} "
              f"| take recall {metrics['take_recall']:.5f} | predicted take rate {metrics['predicted_take_rate']:.5f}")


if __name__ == "__main__":
    main()
