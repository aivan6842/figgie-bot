"""Check a tree quote conditional with a neural take gate and take conditional."""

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
from neural import SLOTS, load_policy


def neural_probabilities(paths, model, config):
    chunks = []
    for table, targets, logits in validation_predictions(paths, model, config):
        chunks.append((
            np.asarray(table["game_id"].to_pylist()),
            table["round_id"].to_numpy(),
            table["seq_id"].to_numpy(),
            targets,
            logits.double().softmax(dim=1).numpy(),
        ))
    return tuple(np.concatenate(parts) for parts in zip(*chunks))


def align(neural, trees):
    game, round_id, sequence, labels, neural_joint = neural
    tree_game, tree_round, tree_seq = (trees[field] for field in ("game_id", "round_id", "seq_id"))
    neural_order = np.lexsort((sequence, round_id, game))
    tree_order = np.lexsort((tree_seq, tree_round, tree_game))
    for ours, theirs in ((game, tree_game), (round_id, tree_round), (sequence, tree_seq)):
        if not np.array_equal(ours[neural_order], theirs[tree_order]):
            raise ValueError("Tree and neural validation row keys differ")
    sorted_game = game[neural_order]
    sorted_round = round_id[neural_order]
    sorted_sequence = sequence[neural_order]
    duplicates = (
        (sorted_game[1:] == sorted_game[:-1])
        & (sorted_round[1:] == sorted_round[:-1])
        & (sorted_sequence[1:] == sorted_sequence[:-1])
    )
    if duplicates.any():
        raise ValueError("Validation row keys are not unique")
    labels = labels[neural_order]
    if not np.array_equal(labels, trees["target"][tree_order]):
        raise ValueError("Tree and neural labels differ after alignment")
    return labels, neural_joint[neural_order], trees["quote_probs"][tree_order]


def metrics(labels, joint):
    rows = np.arange(len(labels))
    true_prob = joint[rows, labels]
    if (true_prob <= 0).any() or not np.allclose(joint.sum(axis=1), 1):
        raise ValueError("Invalid joint probabilities")
    take = labels >= SLOTS
    mass = joint[:, SLOTS:].sum(axis=1)
    probability = probability_metrics(labels, mass, np.log(true_prob))
    result = {
        **hard_metrics(labels, joint.argmax(axis=1)),
        **{key: value for key, value in probability.items() if key != "take_reliability"},
        "take_ap": average_precision_score(take, mass),
    }
    for name, select, start in (("quote", ~take, 0), ("take", take, SLOTS)):
        conditional = joint[select, start:start + SLOTS]
        result[f"{name}_nll"] = -np.log(true_prob[select] / conditional.sum(axis=1)).mean().item()
        result[f"{name}_accuracy"] = (conditional.argmax(axis=1) == labels[select] - start).mean().item()
    return result


def compare(labels, neural_joint, tree_quote):
    if not np.isfinite(tree_quote).all() or (tree_quote < 0).any() or not np.allclose(tree_quote.sum(axis=1), 1):
        raise ValueError("Invalid tree quote probabilities")
    neural_quote = neural_joint[:, :SLOTS]
    neural_take = neural_joint[:, SLOTS:]
    quote_mass = neural_quote.sum(axis=1, keepdims=True)
    unrestricted_quote = quote_mass * tree_quote
    # Retain the neural policy's masked support for the deployment candidates.
    # Fall back to its own quote probabilities if the supports do not intersect.
    masked_tree = tree_quote * (neural_quote > 0)
    masked_total = masked_tree.sum(axis=1, keepdims=True)
    matched = masked_total[:, 0] > 0
    replacement_quote = neural_quote.copy()
    replacement_quote[matched] = quote_mass[matched] * masked_tree[matched] / masked_total[matched]
    variants = {
        "neural": neural_quote,
        "tree_quote_component_only": unrestricted_quote,
        "tree_quote_neural_mask": replacement_quote,
        "equal_quote_blend_neural_mask": 0.5 * (neural_quote + replacement_quote),
    }
    result = {}
    for name, quote in variants.items():
        result[name] = metrics(labels, np.column_stack((quote, neural_take)))
        result[name]["rows_with_quote_probability_outside_neural_mask"] = int(
            np.count_nonzero(((quote > 0) & (neural_quote == 0)).any(axis=1))
        )
    result["quote_support_fallback_rows"] = int(np.count_nonzero(~matched & (quote_mass[:, 0] > 0)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tree_predictions", type=Path)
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
    with np.load(args.tree_predictions, allow_pickle=False) as trees:
        labels, neural_joint, tree_quote = align(neural_probabilities(paths, model, config), trees)
    result = compare(labels, neural_joint, tree_quote)
    result["checkpoint"] = str(args.checkpoint)
    result["checkpoint_sha256"] = sha256(checkpoint).hexdigest()
    result["tree_predictions"] = str(args.tree_predictions)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for variant in ("neural", "tree_quote_component_only", "tree_quote_neural_mask", "equal_quote_blend_neural_mask"):
        row = result[variant]
        print(f"{variant} | NLL {row['joint_nll']:.6f} | macro F1 {row['macro_f1']:.5f} "
              f"| quote NLL {row['quote_nll']:.6f} | quote accuracy {row['quote_accuracy']:.5f}")


if __name__ == "__main__":
    main()
