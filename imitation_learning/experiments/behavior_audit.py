"""Compare sampled action labels with observed behavior on fixed logged states."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import torch

from neural import KINDS, LABELS, SIDES, SLOTS, SUITS, category, load_policy, numeric
from neural import read_original, state_features


def sequence_groups(table, keep):
    """Return rows ordered by game, round, actor, and then original action sequence."""
    game = pc.dictionary_encode(table["game_id"].combine_chunks()).indices.to_numpy()[keep]
    rounds = numeric(table, "round_id")[keep]
    actors = numeric(table, "bot_id")[keep]
    order = np.lexsort((np.arange(len(game)), actors, rounds, game))
    groups = np.column_stack((game[order], rounds[order], actors[order]))
    starts = np.r_[True, np.any(groups[1:] != groups[:-1], axis=1)]
    return order, starts.cumsum()


def statistics(labels, order, groups):
    """Return sufficient counts for action marginals and same-actor transitions."""
    counts = {
        name: (count, len(labels))
        for name, count in zip(LABELS, np.bincount(labels, minlength=len(LABELS)))
    }
    kind, slot = np.divmod(labels, SLOTS)
    suit, side = np.divmod(slot, len(SIDES))
    counts["take share"] = ((kind == 1).sum(), len(labels))
    for value, name in enumerate(SUITS):
        counts[f"{name} share"] = ((suit == value).sum(), len(labels))
    for value, name in enumerate(KINDS):
        in_kind = kind == value
        counts[f"ask slot share given {name}"] = ((in_kind & (side == 1)).sum(), in_kind.sum())

    for lag in (1, 4):
        same_group = groups[:-lag] == groups[lag:]
        previous = order[:-lag][same_group]
        current = order[lag:][same_group]
        both_quote = (kind[previous] == 0) & (kind[current] == 0)
        both_take = (kind[previous] == 1) & (kind[current] == 1)
        same_suit = suit[previous] == suit[current]
        same_side = side[previous] == side[current]
        prefix = f"lag {lag}: "
        counts[prefix + "same suit"] = (same_suit.sum(), len(previous))
        counts[prefix + "same slot"] = ((same_suit & same_side).sum(), len(previous))
        counts[prefix + "same label"] = ((labels[previous] == labels[current]).sum(), len(previous))
        counts[prefix + "same slot given both quote"] = (
            (same_suit & same_side & both_quote).sum(), both_quote.sum()
        )
        counts[prefix + "same slot given both take"] = (
            (same_suit & same_side & both_take).sum(), both_take.sum()
        )
    return counts


def anchored_totals(observed, probabilities, order, groups):
    """Sum the current action's probability of repeating the recorded prior action."""
    stats = {}
    for lag in (1, 4):
        same_group = groups[:-lag] == groups[lag:]
        current = order[lag:][same_group]
        previous_label = observed[order[:-lag][same_group]]
        previous_kind, previous_slot = np.divmod(previous_label, SLOTS)
        previous_suit = previous_slot // len(SIDES)
        current_probs = probabilities[current]
        kind_probs = current_probs.reshape(-1, len(KINDS), SLOTS).sum(axis=2)
        slot_probs = current_probs.reshape(-1, len(KINDS), SLOTS).sum(axis=1)
        suit_probs = slot_probs.reshape(-1, len(SUITS), len(SIDES)).sum(axis=2)
        rows = np.arange(len(current))
        exact = current_probs[rows, previous_label]
        prefix = f"lag {lag}: "
        stats[prefix + "same suit"] = (suit_probs[rows, previous_suit].sum(), len(rows))
        stats[prefix + "same slot"] = (slot_probs[rows, previous_slot].sum(), len(rows))
        stats[prefix + "same label"] = (exact.sum(), len(rows))
        for kind, name in enumerate(KINDS):
            in_kind = previous_kind == kind
            stats[prefix + f"same slot given both {name}"] = (
                exact[in_kind].sum(), kind_probs[in_kind, kind].sum(),
            )
    return stats


@torch.inference_mode()
def evaluate(paths, checkpoint, replicates, seed):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model, args = load_policy(checkpoint)
    rng = np.random.default_rng(seed)
    totals = {}
    anchored = {}
    actors = 0
    rows = 0
    for path in paths:
        table = read_original(path, history=True)
        if len(table) == 0:
            continue
        local, shared, legal, observed = state_features(
            table, history=args.history, relative_prices=args.relative_prices,
            spread_mask=args.spread_mask, detailed_history=args.detailed_history,
        )
        if len(observed) == 0:
            continue
        keep = category(table, "action_type", KINDS) >= 0
        order, groups = sequence_groups(table, keep)
        rows += len(observed)
        actors += groups[-1]
        probabilities = []
        for start in range(0, len(observed), 4096):
            batch = slice(start, start + 4096)
            tensors = [torch.from_numpy(array[batch]) for array in (local, shared, legal)]
            probabilities.append(model(*tensors).softmax(dim=1).numpy())
        probabilities = np.concatenate(probabilities).astype(np.float64)
        cdf = probabilities.cumsum(axis=1)
        if not np.allclose(cdf[:, -1], 1):
            raise ValueError(f"Invalid action probabilities in {path}")
        probabilities /= cdf[:, -1:]
        cdf /= cdf[:, -1:]
        for name, counts in anchored_totals(observed, probabilities, order, groups).items():
            anchored.setdefault(name, np.zeros(2))[:] += counts
        for replicate in range(replicates + 1):
            labels = observed if replicate == 0 else (
                rng.random((len(observed), 1)) >= cdf
            ).sum(axis=1)
            for name, counts in statistics(labels, order, groups).items():
                totals.setdefault(name, np.zeros((replicates + 1, 2), dtype=np.int64))
                totals[name][replicate] += counts

    metrics = {}
    for name, (counts, support) in ((name, values.T) for name, values in totals.items()):
        valid = support > 0
        sampled = counts[1:][valid[1:]] / support[1:][valid[1:]]
        metrics[name] = {
            "observed": float(counts[0] / support[0]) if valid[0] else None,
            "observed_n": int(support[0]),
            "sample_mean": float(sampled.mean()) if sampled.size else None,
            "sample_interval_95": np.quantile(sampled, [0.025, 0.975]).tolist() if sampled.size else None,
            "sample_replicates_with_support": int(sampled.size),
            "sample_mean_n": float(support[1:].mean()),
        }
        if name in anchored:
            numerator, denominator = anchored[name]
            metrics[name]["anchored_expected"] = float(numerator / denominator) if denominator else None
            metrics[name]["anchored_expected_n"] = float(denominator)
    return {
        "rows": rows, "actor_rounds": int(actors), "shards": len(paths),
        "replicates": replicates, "seed": seed, "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=64)
    parser.add_argument("--seed", type=int, default=422)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.shards.glob("*.parquet"))
    if not paths or args.replicates < 2:
        parser.error("Expected Parquet shards and at least two sample replicates.")
    result = evaluate(paths, args.checkpoint, args.replicates, args.seed)
    result.update(checkpoint=str(args.checkpoint), data=str(args.shards))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
