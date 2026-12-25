"""Split formatted rounds by game and augment training rounds with Figgie symmetries."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import blake2b
from itertools import permutations
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from format_recordings import ROOT, SUITS, schema


# The first two suits are black and the last two red. Keep partners together.
SUIT_MAPS = [
    dict(zip(SUITS, order)) for order in permutations(SUITS)
    if set(order[:2]) in (set(SUITS[:2]), set(SUITS[2:]))
]
GAPS = ["ms_since_prev_bot_action", "ms_since_prev_market_event",
        *(f"{suit}_ms_since_last_fill" for suit in SUITS)]


def stable_seed(*parts):
    key = "|".join(map(str, parts)).encode()
    return int.from_bytes(blake2b(key, digest_size=8).digest(), "big")


def jitter_clock(table, rng, jitter_ms):
    # Warp one timeline for the entire round. Half-gap bounds prevent crossings.
    times = table["timestamp_utc"].cast(pa.int64()).to_numpy()
    if np.any(np.diff(times) < 0):
        raise ValueError("timestamps out of sequence")
    unique, indices = np.unique(times, return_inverse=True)
    bounds = np.maximum(0, (np.diff(unique) - 1) // 2)
    shifts = rng.integers(-jitter_ms, jitter_ms + 1, size=len(unique))
    shifts[1:] = np.maximum(shifts[1:], -bounds)
    shifts[:-1] = np.minimum(shifts[:-1], bounds)
    shifts[0] = shifts[-1] = 0
    offsets = shifts[indices]
    result = {"timestamp_utc": pa.array(times + offsets, type=table["timestamp_utc"].type)}

    # Some prior market events (e.g. automatic clears) have no action row.
    # Interpolate their offsets too. The game clock is a separate whole-second feed.
    for name in GAPS:
        gaps = table[name].to_numpy()
        previous = times - gaps
        prior_offsets = np.rint(np.interp(previous, unique, shifts))
        adjusted = gaps + offsets - prior_offsets
        result[name] = pa.array(adjusted, mask=np.isnan(gaps), type=pa.int64())
    return result


def remap(column, mapping):
    keys = pa.array(list(mapping), type=column.type)
    values = pa.array(list(mapping.values()), type=column.type)
    indices = pc.index_in(column, value_set=keys)
    return pc.coalesce(pc.take(values, indices), column)


def variants(table, seed, jitter_ms):
    game = table["game_id"][0].as_py()
    round_id = table["round_id"][0].as_py()
    # Stable assignment keeps previously held-out games held out as data grows.
    bucket = stable_seed(seed, game) % 100
    split = "train" if bucket < 60 else "validation" if bucket < 80 else "test"
    original = table.append_column("source_game_id", table["game_id"])
    yield split, original.append_column("variant_id", pa.repeat(pa.scalar(0, pa.int8()), len(table)))
    if split != "train":
        return

    seats = sorted(table["bot_id"].unique().to_pylist())
    for number, suits in enumerate(SUIT_MAPS[1:], 1):
        rng = np.random.default_rng(stable_seed(seed, game, round_id, number))
        seat_map = dict(zip(seats, rng.permutation(seats)))
        columns = dict(zip(original.column_names, original.columns))
        columns["game_id"] = pa.repeat(f"{game}#aug{number}", len(table))
        columns["variant_id"] = pa.repeat(pa.scalar(number, pa.int8()), len(table))
        if jitter_ms:
            columns.update(jitter_clock(table, rng, jitter_ms))
        for name, column in zip(table.column_names, table.columns):
            if name in ("goal_suit", "common_suit", "action_suit"):
                columns[name] = remap(column, suits)
            elif name == "bot_id" or name.endswith("_seat_id"):
                columns[name] = remap(column, seat_map)

        # Rename simultaneously, including quote IDs, ownership and fill histories.
        renamed = columns.copy()
        for name, column in columns.items():
            if name.startswith("hand_"):
                renamed["hand_" + suits[name[5:]]] = column
            else:
                prefix, separator, suffix = name.partition("_")
                if prefix in suits:
                    renamed[suits[prefix] + separator + suffix] = column
        yield split, pa.table(renamed)


def write_batch(job):
    index, paths, output, seed, jitter_ms = job
    batches = {"train": [], "validation": [], "test": []}
    expected = schema()
    for path in paths:
        table = pq.ParquetFile(path).read(use_threads=False)
        if table.schema != expected or not len(table):
            raise ValueError(f"Expected a nonempty formatted round in {path}")
        for split, variant in variants(table, seed, jitter_ms):
            batches[split].append(variant)
    counts = {}
    for split, tables in batches.items():
        if tables:
            combined = pa.concat_tables(tables)
            pq.write_table(combined, output / split / f"part-{index:05}.parquet", compression="zstd")
            counts[split] = (len(tables), len(combined))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "formatted_data")
    parser.add_argument("--output", type=Path, default=ROOT / "augmented_data",
                        help="New directory for train, validation and test Parquet shards")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jitter-ms", type=int, default=50, help="Maximum timestamp shift, 0 disables")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    paths = sorted(args.data_dir.glob("*.parquet"))
    if not paths or args.workers < 1 or args.jitter_ms < 0:
        parser.error("Provide formatted Parquets, positive workers and nonnegative jitter")
    if args.output.exists() or args.output.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error("Choose a new output directory outside the input dataset")

    totals = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        output = Path(staging) / "dataset"
        for split in ("train", "validation", "test"):
            (output / split).mkdir(parents=True)
        jobs = [(i, paths[i:i + 32], output, args.seed, args.jitter_ms)
                for i in range(0, len(paths), 32)]
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            for counts in pool.map(write_batch, jobs):
                for split, (rounds, rows) in counts.items():
                    total = totals.setdefault(split, [0, 0])
                    total[0] += rounds
                    total[1] += rows
        output.rename(args.output)
    for split, (rounds, rows) in totals.items():
        print(f"{split}: {rounds:,} round versions, {rows:,} actions")


if __name__ == "__main__":
    main()
