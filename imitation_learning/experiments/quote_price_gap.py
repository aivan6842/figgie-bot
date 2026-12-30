"""Compare the sandbox quote price default with prices recorded on matched states."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeRegressor

SUITS = ("clubs", "diamonds", "hearts", "spades")
BOOK_FIELDS = ("bid_price", "ask_price", "last_fill_price")


def quote_rows(paths):
    columns = [
        "game_id", "action_suit", "action_side", "action_price", "round_elapsed_ms",
        *(f"{suit}_{field}" for suit in SUITS for field in BOOK_FIELDS),
        *(f"hand_{suit}" for suit in SUITS),
    ]
    frame = ds.dataset([str(path) for path in paths], format="parquet").to_table(
        columns=columns,
        filter=(ds.field("action_type") == "quote") & ds.field("round_elapsed_ms").is_valid(),
        use_threads=False,
    ).to_pandas(use_threads=False)
    frame = frame.dropna(subset=["action_price"])
    groups = []
    for suit in SUITS:
        rows = frame.loc[frame["action_suit"] == suit].copy()
        ask = rows["action_side"].eq("ask")
        rows["bid"] = rows[f"{suit}_bid_price"]
        rows["ask"] = rows[f"{suit}_ask_price"]
        rows["fill"] = rows[f"{suit}_last_fill_price"]
        rows["same_side"] = rows["ask"].where(ask, rows["bid"])
        rows["opposite"] = rows["bid"].where(ask, rows["ask"])
        rows["is_ask"] = ask
        rows["owned"] = rows[f"hand_{suit}"]
        groups.append(rows)
    return pd.concat(groups, ignore_index=True)


def default_price(rows):
    ask = rows["is_ask"].to_numpy()
    same = rows["same_side"].to_numpy()
    opposite = rows["opposite"]
    reference = rows["fill"].fillna(8).to_numpy()
    opening_ask = np.maximum(np.minimum(99, reference + 2), opposite.fillna(0) + 1)
    opening_bid = np.minimum(np.maximum(1, reference - 2), opposite.fillna(100) - 1)
    return np.where(np.isnan(same), np.where(ask, opening_ask, opening_bid),
                    same + np.where(ask, -1, 1))


def sandbox_book_admits(rows, price):
    ask = rows["is_ask"].to_numpy()
    same = rows["same_side"].to_numpy()
    opposite = rows["opposite"].to_numpy()
    improves = np.isnan(same) | np.where(ask, price < same, price > same)
    uncrossed = np.isnan(opposite) | np.where(ask, price > opposite, price < opposite)
    return (price >= 1) & (price <= 99) & improves & uncrossed


def summarize(rows, prediction):
    actual = rows["action_price"].to_numpy()
    sandbox = rows["sandbox_price"].to_numpy()
    ask = rows["is_ask"].to_numpy()
    opposite = rows["opposite"].to_numpy()
    bound = np.where(np.isnan(opposite), np.where(ask, 0, 100), opposite)
    clipped = np.clip(prediction, np.where(ask, bound + 1, 1), np.where(ask, 99, bound - 1))
    hybrid = np.where(rows["same_side"].isna(), clipped, sandbox)
    more_aggressive = np.where(ask, actual - sandbox, sandbox - actual)
    return {
        "quotes": len(rows),
        "games": rows["game_id"].nunique(),
        "sandbox_mae": float(np.mean(abs(sandbox - actual))),
        "sandbox_exact_rate": float(np.mean(sandbox == actual)),
        "sandbox_mean_aggressiveness_error": float(more_aggressive.mean()),
        "sandbox_price_rejected_by_book_rate": float(np.mean(~sandbox_book_admits(rows, sandbox))),
        "observed_price_rejected_by_book_rate": float(np.mean(~sandbox_book_admits(rows, actual))),
        "tree_mae": float(np.mean(abs(prediction - actual))),
        "tree_exact_rate": float(np.mean(prediction == actual)),
        "tree_price_rejected_by_book_rate": float(np.mean(~sandbox_book_admits(rows, prediction))),
        "hybrid_mae": float(np.mean(abs(hybrid - actual))),
        "hybrid_price_rejected_by_book_rate": float(np.mean(~sandbox_book_admits(rows, hybrid))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("formatted_data"))
    parser.add_argument("--max-files", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.data.glob("*.parquet"))
    if args.max_files < 2 or len(paths) < 2:
        parser.error("at least two Parquet files are required")
    rng = np.random.default_rng(args.seed)
    selected = sorted(rng.choice(len(paths), size=min(args.max_files, len(paths)), replace=False))
    rows = quote_rows([paths[index] for index in selected])
    if rows["game_id"].nunique() < 2:
        parser.error("at least two games with recorded quote observations are required")
    rows["sandbox_price"] = default_price(rows)
    train, test = next(GroupShuffleSplit(test_size=0.2, random_state=args.seed).split(
        rows, groups=rows["game_id"],
    ))
    columns = ["bid", "ask", "fill", "is_ask", "owned", "round_elapsed_ms"]
    features = rows[columns].fillna(-1)
    model = DecisionTreeRegressor(max_depth=8, min_samples_leaf=64, random_state=args.seed)
    model.fit(features.iloc[train], rows["action_price"].iloc[train])
    prediction = np.rint(model.predict(features.iloc[test]))
    held_out = rows.iloc[test]
    masks = {
        "all": np.ones(len(test), dtype=bool),
        "bid": ~held_out["is_ask"].to_numpy(),
        "ask": held_out["is_ask"].to_numpy(),
        "empty_same_side": held_out["same_side"].isna().to_numpy(),
        "occupied_same_side": held_out["same_side"].notna().to_numpy(),
    }
    result = {
        "files": len(selected),
        "seed": args.seed,
        "metrics": {name: summarize(held_out.loc[mask], prediction[mask])
                    for name, mask in masks.items() if mask.any()},
    }
    report = json.dumps(result, indent=2)
    print(report)
    if args.output is not None:
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
