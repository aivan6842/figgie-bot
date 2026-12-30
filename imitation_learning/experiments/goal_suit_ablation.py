"""Compare hand-only and public-history goal-suit predictions on held-out games."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from goal_suit_features import GoalSuitFeatures, goal_columns

HAND = ["hand_spades", "hand_clubs", "hand_hearts", "hand_diamonds"]
BATCH = 4096


def compare(frame, seed, snapshot_only=False):
    train, test = next(GroupShuffleSplit(test_size=0.2, random_state=seed).split(
        frame, groups=frame["game_id"],
    ))
    labels = frame["goal_suit"].to_numpy()
    clock = frame["time_remaining_s"].to_numpy(dtype=float)[test]
    if snapshot_only:
        market_columns = [
            column for column in goal_columns
            if column.endswith(("_bid_price", "_ask_price", "_last_fill_price", "_ms_since_last_fill"))
        ]
        snapshot_columns = [*HAND, "time_remaining_s", "cash", *market_columns]
        snapshot = frame[snapshot_columns].fillna(-1).to_numpy(dtype=np.float32)
        encoders = (("hand_and_snapshot", lambda ids: snapshot[ids]),)
    else:
        hand = frame[HAND].to_numpy(dtype=np.float32)
        market = GoalSuitFeatures(frame, train)
        encoders = (("hand", lambda ids: hand[ids]), ("hand_and_market", market.flat_batch))
    phases = {
        "all": np.ones(len(test), dtype=bool),
        "early": clock > 160,
        "middle": (clock > 80) & (clock <= 160),
        "late": clock <= 80,
    }
    for name, encode in encoders:
        model = DecisionTreeClassifier(max_depth=8, min_samples_leaf=64, random_state=seed)
        with TemporaryDirectory() as directory:
            matrix = np.memmap(Path(directory) / "train.dat", dtype=np.float32, mode="w+",
                               shape=(len(train), encode(train[:1]).shape[1]))
            try:
                for start in range(0, len(train), BATCH):
                    matrix[start:start + BATCH] = encode(train[start:start + BATCH])
                model.fit(matrix, labels[train])
            finally:
                del matrix
        batches = []
        for start in range(0, len(test), BATCH):
            values = encode(test[start:start + BATCH])
            leaf_size = model.tree_.n_node_samples[model.apply(values), None]
            # Add one example per suit so unseen leaf classes have finite log loss.
            batches.append((model.predict_proba(values) * leaf_size + 1) / (leaf_size + len(model.classes_)))
        probabilities = np.concatenate(batches)
        predictions = model.classes_[probabilities.argmax(axis=1)]
        for phase, mask in phases.items():
            if mask.any():
                yield {
                    "model": name, "phase": phase, "rows": int(mask.sum()),
                    "games": frame["game_id"].iloc[test[mask]].nunique(),
                    "log_loss": log_loss(labels[test][mask], probabilities[mask], labels=model.classes_),
                    "accuracy": accuracy_score(labels[test][mask], predictions[mask]),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("formatted_data"))
    parser.add_argument("--max-files", type=int, default=256, help="random Parquet files to read, 0 uses all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--snapshot-only", action="store_true",
                        help="evaluate a lightweight model without earlier quote or fill sequences")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_files < 0 or args.seed < 0:
        parser.error("--max-files and --seed must be nonnegative")
    paths = sorted(args.data.glob("*.parquet"))
    if not paths:
        parser.error(f"No Parquet files in {args.data}")
    if 0 < args.max_files < len(paths):
        ids = np.random.default_rng(args.seed).choice(len(paths), args.max_files, replace=False)
        paths = [paths[i] for i in sorted(ids)]
    frame = ds.dataset([str(path) for path in paths], format="parquet").to_table(columns=goal_columns).to_pandas()
    if frame["game_id"].nunique() < 2 or frame["goal_suit"].nunique() != 4:
        parser.error("The experiment needs at least two games and examples of all four goal suits")
    results = pd.DataFrame(compare(frame, args.seed, args.snapshot_only))
    filename = "goal_suit_snapshot.csv" if args.snapshot_only else "goal_suit_ablation.csv"
    output = args.output or (
        Path(__file__).resolve().parents[1] / "artifacts" / "behavior_cloning" / filename
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(results.to_string(index=False))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
