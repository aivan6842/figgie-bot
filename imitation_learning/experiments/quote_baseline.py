"""Evaluate inexpensive conditional quote policies on the fixed validation split."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SUITS = ("spades", "hearts", "clubs", "diamonds")
SIDES = ("bid", "ask")
BOOK = tuple(f"{suit}_{side}" for suit in SUITS for side in SIDES)
COLUMNS = (
    "action_type", "action_side", "action_suit", "action_price", "bot_id", "variant_id", "cash",
    *(f"hand_{suit}" for suit in SUITS),
    *(f"{slot}_price" for slot in BOOK),
    *(f"{slot}_seat_id" for slot in BOOK),
)
PRICE_THRESHOLDS = np.array([1, 5, 10, 20])
NUM_PRICE_BUCKETS = len(PRICE_THRESHOLDS) + 1
NUM_BINS = 2 * 5 * NUM_PRICE_BUCKETS**2 * 2
SIDE_IDS = np.tile([0, 1], len(SUITS))
OTHER_SIDES = np.arange(len(BOOK)) ^ 1
SPLITS = ("train", "validation")


def quote_batches(data_dir, split):
    files = sorted((data_dir / split).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No files for {split} in {data_dir}")
    for path in files:
        with pq.ParquetFile(path) as file:
            for batch in file.iter_batches(batch_size=16384, columns=COLUMNS, use_threads=False):
                if split == "validation" and pc.any(pc.not_equal(batch["variant_id"], 0)).as_py():
                    raise ValueError(f"Validation contains augmented variants in {path}")
                quotes = batch.filter(pc.equal(batch["action_type"], "quote"))
                if len(quotes):
                    yield quotes


def encode(batch):
    def integers(name, missing=None):
        column = batch[name]
        if missing is not None:
            column = pc.fill_null(column, missing)
        return column.to_numpy(zero_copy_only=False)

    suit = pc.index_in(batch["action_suit"], value_set=pa.array(SUITS))
    side = pc.index_in(batch["action_side"], value_set=pa.array(SIDES))
    if suit.null_count or side.null_count:
        raise ValueError("Unexpected quote suit or side")
    targets = 2 * suit.to_numpy() + side.to_numpy()
    cash = integers("cash")
    hands = np.column_stack([integers(f"hand_{suit}") for suit in SUITS]).repeat(2, axis=1)
    prices = np.column_stack([integers(f"{slot}_price", 0) for slot in BOOK])
    owners = np.column_stack([integers(f"{slot}_seat_id", -1) for slot in BOOK])
    own_quote = owners == integers("bot_id")[:, None]
    eligible = np.where(SIDE_IDS == 0, cash[:, None] > 0, hands > 0)
    price_bins = np.searchsorted(PRICE_THRESHOLDS, prices, side="right")
    context = np.broadcast_to(SIDE_IDS, prices.shape)
    context = context * 5 + np.clip(hands, 0, 4)
    context = context * NUM_PRICE_BUCKETS + price_bins
    context = context * NUM_PRICE_BUCKETS + price_bins[:, OTHER_SIDES]
    context = context * 2 + own_quote

    rows = np.arange(len(batch))
    target_prices = integers("action_price")
    bad_prices = (target_prices < 1) | (target_prices > 99) | ((side.to_numpy() == 0) & (target_prices > cash))
    return targets, eligible, context, bad_prices, rows


def evaluate(data_dir):
    successes = np.zeros(NUM_BINS, dtype=np.int64)
    exposure = np.zeros_like(successes)
    results = {}
    for split in SPLITS:
        if split == "validation":
            # Beta(1, 1) prior keeps rare contexts from assigning zero probability.
            rates = (successes + 1) / (exposure + 2)
        row_count = invalid_slot = invalid_price = empty = 0
        correct = np.zeros(2, dtype=np.int64)
        losses = np.zeros(2)
        scored = 0
        for batch in quote_batches(data_dir, split):
            targets, eligible, context, bad_prices, rows = encode(batch)
            row_count += len(batch)
            invalid_slot += (~eligible[rows, targets]).sum().item()
            invalid_price += bad_prices.sum().item()
            empty += (~eligible.any(axis=1)).sum().item()
            if split == "train":
                exposure += np.bincount(context[eligible], minlength=NUM_BINS)
                valid = eligible[rows, targets]
                successes += np.bincount(context[rows[valid], targets[valid]], minlength=NUM_BINS)
                continue

            # Exclude only impossible target slots from finite aggregates, while
            # exposing their counts and the resulting infinite full-split NLL.
            valid = eligible[rows, targets]
            scored += valid.sum().item()
            for index, weights in enumerate((eligible, rates[context] * eligible)):
                correct[index] += (weights.argmax(axis=1)[valid] == targets[valid]).sum()
                target_weights = weights[rows[valid], targets[valid]]
                losses[index] -= np.log(target_weights / weights[valid].sum(axis=1)).sum()

        results[split] = {
            "quote_rows": row_count,
            "recorded_slot_excluded": invalid_slot,
            "recorded_price_invalid": invalid_price,
            "no_eligible_slots": empty,
        }
        if split == "validation":
            for i, name in enumerate(("uniform_eligible", "empirical_context")):
                results[split][name] = {
                    "scored_rows": scored,
                    "accuracy": correct[i].item() / row_count,
                    "nll": None if invalid_slot else losses[i].item() / row_count,
                    "eligible_target_nll": losses[i].item() / scored,
                }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("augmented_data"))
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    print(json.dumps(evaluate(args.data_dir), indent=2))


if __name__ == "__main__":
    main()
