"""Train a shared-suit action policy on the original Figgie recording splits."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


SUITS = ("spades", "hearts", "clubs", "diamonds")
PAIR = [2, 3, 0, 1]
SIDES = ("bid", "ask")
KINDS = ("quote", "take")
SLOTS = len(SUITS) * len(SIDES)
LABELS = [f"{kind} / {side} / {suit}" for kind in KINDS for suit in SUITS for side in SIDES]
BOOKS = [f"{suit}_{side}" for suit in SUITS for side in SIDES]
COLUMNS = [
    "variant_id", "game_id", "round_id", "seq_id", "bot_id", "time_remaining_s", "cash",
    "ms_since_prev_bot_action", "ms_since_prev_market_event",
    "action_type", "action_side", "action_suit", "action_price", "timestamp_utc",
    "maker_seat_id",
    *[f"hand_{suit}" for suit in SUITS],
    *[f"{book}_{key}" for book in BOOKS for key in ("price", "seat_id")],
    *[f"{suit}_{key}" for suit in SUITS for key in ("last_fill_price", "ms_since_last_fill")],
]


def numeric(table, name, default=0):
    return pc.fill_null(table[name], default).to_numpy().astype(np.int32, copy=False)


def category(table, name, values):
    return pc.fill_null(pc.index_in(table[name], value_set=pa.array(values)), -1).to_numpy()


def read_original(path, history):
    columns = COLUMNS if history else [
        name for name in COLUMNS if name not in {
            "game_id", "round_id", "seq_id", "action_price", "timestamp_utc", "maker_seat_id"
        }
    ]
    table = pq.read_table(path, columns=columns, filters=[("variant_id", "=", 0)], use_threads=False)
    if history:
        order = pc.sort_indices(table, sort_keys=[("game_id", "ascending"), ("round_id", "ascending"),
                                                   ("seq_id", "ascending")])
        table = table.take(order)
    return table


def stack_numeric(table, names, default=0):
    return np.column_stack([numeric(table, name, default) for name in names])


def elapsed_feature(milliseconds):
    return np.where(milliseconds >= 0, np.log1p(np.maximum(milliseconds, 0) / 100) / 5, -1)


def round_history(table, kinds, suits, sides, actors, detailed):
    """Per-suit strictly prior quote/fill activity and inferred inventory deltas."""
    size = len(table)
    rows = np.arange(size)
    round_ids = numeric(table, "round_id")
    boundary = np.r_[True, (
        (round_ids[1:] != round_ids[:-1])
        | pc.not_equal(table["game_id"].slice(1), table["game_id"].slice(0, size - 1)).to_numpy()
    )]
    starts = np.maximum.accumulate(np.where(boundary, rows, 0))
    if np.any((np.diff(numeric(table, "seq_id")) <= 0) & ~boundary[1:]):
        raise ValueError("Each round needs unique, ascending sequence IDs")
    rounds = boundary.cumsum(dtype=np.int32)
    # Each augmented shard contains whole rounds. The leading zero in each
    # prefix array ensures that the current row is excluded.
    recent_starts = np.maximum(starts, rows - 16)
    timestamps = table["timestamp_utc"].cast(pa.int64()).to_numpy()
    prices = numeric(table, "action_price")
    makers = numeric(table, "maker_seat_id", -1)
    seats = (actors[:, None] + np.arange(4)) % 4

    def relative(values):
        return np.take_along_axis(values, seats, axis=1)

    def preceding(mask):
        last = np.maximum.accumulate(np.where(mask, rows, -1))
        return np.r_[-1, last[:-1]]

    if detailed:
        own_last = np.column_stack([preceding(actors == seat) for seat in range(4)])[rows, actors]
        own_recent = [own_last]
        for _ in range(3):
            last = own_recent[-1]
            own_recent.append(np.where(last >= starts, own_last[np.maximum(last, 0)], -1))

    suit_features = []
    for suit in range(len(SUITS)):
        at_suit = suits == suit
        quote = at_suit & (kinds == 0)
        take = at_suit & (kinds == 1)
        quote_features = []
        for side in range(2):
            slot_quote = quote & (sides == side)
            events = slot_quote[:, None] & (actors[:, None] == np.arange(4))
            prefix = np.vstack((np.zeros((1, 4), dtype=np.int32), events.cumsum(0, dtype=np.int32)))
            recent_count = relative(prefix[rows] - prefix[recent_starts])
            full_count = relative(prefix[rows] - prefix[starts])
            last = np.vstack((np.full((1, 4), -1), np.maximum.accumulate(
                np.where(events, rows[:, None], -1), axis=0
            )))[:-1]
            last = relative(last)
            prior = last >= starts[:, None]
            age = np.where(prior, timestamps[:, None] - timestamps[np.maximum(last, 0)], -1)
            prior_price = np.where(prior, prices[np.maximum(last, 0)], 0)
            # A round offset allows a vectorized peak that resets each round.
            offset = 128 * rounds[:, None]
            peak = np.maximum.accumulate(offset + np.where(events, prices[:, None], 0), axis=0)
            peak = np.vstack((np.zeros((1, 4), dtype=np.int32), peak - offset))[:-1]
            peak[boundary] = 0
            quote_features.extend((
                np.log1p(recent_count), np.log1p(full_count) / 2, elapsed_feature(age),
                np.log1p(prior_price), np.log1p(relative(peak)),
            ))
            if detailed:
                last_quote = preceding(slot_quote)
                last_take = preceding(take & (sides == side))
                last_two = last_quote[np.maximum(last_quote, 0)]
                last_safe = np.maximum(last_quote, 0)
                both = (last_quote >= starts) & (last_two >= starts)
                quote_features.extend((
                    elapsed_feature(np.where(last_quote >= starts, timestamps - timestamps[last_safe], -1)),
                    elapsed_feature(np.where(
                        last_take >= starts, timestamps - timestamps[np.maximum(last_take, 0)], -1,
                    )),
                    np.where(both, prices[last_safe] - prices[np.maximum(last_two, 0)], 0) / 10,
                    np.where(last_quote >= starts, prices[last_safe] - prior_price[:, 0], 0) / 10,
                ))
        buyer = np.where(sides == 0, makers, actors)
        seller = np.where(sides == 0, actors, makers)
        bought = take[:, None] & (buyer[:, None] == np.arange(4))
        sold = take[:, None] & (seller[:, None] == np.arange(4))
        buy_prefix = np.vstack((np.zeros((1, 4), dtype=np.int32), bought.cumsum(0, dtype=np.int32)))
        sell_prefix = np.vstack((np.zeros((1, 4), dtype=np.int32), sold.cumsum(0, dtype=np.int32)))
        buys = relative(buy_prefix[rows] - buy_prefix[starts])
        sells = relative(sell_prefix[rows] - sell_prefix[starts])
        if detailed:
            for last in own_recent:
                safe = np.maximum(last, 0)
                valid = (last >= starts) & (suits[safe] == suit)
                action = 2 * kinds[safe] + sides[safe]
                quote_features.extend((
                    valid[:, None] & (action[:, None] == np.arange(4)),
                    np.where(valid, np.log1p(np.maximum(prices[safe], 0)), 0),
                    elapsed_feature(np.where(valid, timestamps - timestamps[safe], -1)),
                ))
        suit_features.append(np.column_stack([
            *quote_features, np.log1p(buys), np.log1p(sells), (buys - sells) / 5,
        ]).astype(np.float32))
    return np.stack(suit_features, axis=1)


def state_features(table, *, history, relative_prices, spread_mask=False, detailed_history=False):
    rows = len(table)
    actors = numeric(table, "bot_id", -1)
    if np.any((actors < 0) | (actors > 3)):
        raise ValueError("Expected all actions to use seat IDs 0–3")
    kinds = category(table, "action_type", KINDS)
    sides = category(table, "action_side", SIDES)
    suits = category(table, "action_suit", SUITS)
    keep = (kinds >= 0) & (sides >= 0) & (suits >= 0)
    illegal_label = (kinds >= 0) & ~keep
    if np.any(illegal_label):
        raise ValueError("Quote or take missing a side or suit")
    labels = (kinds * SLOTS + 2 * suits + sides)[keep].astype(np.int64)
    hands = stack_numeric(table, [f"hand_{suit}" for suit in SUITS])
    cash = numeric(table, "cash")
    book = stack_numeric(table, [f"{book}_price" for book in BOOKS], -1).reshape(rows, 4, 2)
    owners = stack_numeric(table, [f"{book}_seat_id" for book in BOOKS], -1).reshape(rows, 4, 2)
    fills = stack_numeric(table, [f"{suit}_last_fill_price" for suit in SUITS], -1)
    fill_ages = stack_numeric(table, [f"{suit}_ms_since_last_fill" for suit in SUITS], -1)
    history_features = (
        round_history(table, kinds, suits, sides, actors, detailed_history) if history else None
    )
    local, shared, legal = snapshot_features(
        actors, hands, cash, book, owners, fills, fill_ages,
        numeric(table, "time_remaining_s", -1),
        numeric(table, "ms_since_prev_bot_action", -1),
        numeric(table, "ms_since_prev_market_event", -1),
        relative_prices=relative_prices,
        spread_mask=spread_mask,
        history_features=history_features,
    )
    return local[keep].astype(np.float32), shared[keep].astype(np.float32), legal[keep], labels


def snapshot_features(
    actors, hands, cash, book, owners, fills, fill_ages, time_remaining, own_age, market_age,
    *, relative_prices, spread_mask, history_features=None,
):
    """Encode pre-action snapshots without requiring an action table."""
    rows = len(actors)
    quote = np.stack((np.broadcast_to(cash[:, None] >= 1, hands.shape), hands > 0), axis=2)
    if spread_mask:
        bid, ask = np.moveaxis(book, 2, 0)
        tight = (bid >= 1) & (ask >= 1) & (ask - bid <= 1)
        quote &= ~tight[..., None]
        quote[..., 1] &= ask != 1
    take = (owners >= 0) & (owners != actors[:, None, None]) & (book >= 1) & (book <= 99)
    take[..., 0] &= hands > 0
    take[..., 1] &= cash[:, None] >= book[..., 1]
    legal = np.concatenate((quote.reshape(rows, SLOTS), take.reshape(rows, SLOTS)), axis=1)

    # Validity channels preserve the distinction between absent and low prices.
    book_present = book >= 0
    book_prices = np.maximum(book, 0)
    fill_prices = np.maximum(fills, 0)
    owner_offset = (owners - actors[:, None, None]) % 4
    owner_onehot = (owner_offset[..., None] == np.arange(4)) & (owners[..., None] >= 0)
    parts = [
        hands[..., None] / 5, (hands[..., None] > 0), np.log1p(book_prices), book_prices / 20,
        book_present, owner_onehot.reshape(rows, 4, 8), np.log1p(fill_prices[..., None]),
        fill_prices[..., None] / 20, (fills[..., None] >= 0), elapsed_feature(fill_ages[..., None]),
        take,
    ]
    if relative_prices:
        # All references are computed from the same pre-action snapshot.
        bid, ask = np.moveaxis(book_prices, 2, 0)
        has_bid, has_ask = np.moveaxis(book_present, 2, 0)
        reference = np.where(fills >= 0, fills, np.where(has_bid, bid, ask))
        market_mean = reference.sum(axis=1, keepdims=True) / np.count_nonzero(
            reference, axis=1, keepdims=True
        ).clip(1)
        parts.extend([
            (np.where(has_bid & has_ask, ask - bid, 0) / 10)[..., None],
            np.where(book_present & (fills[..., None] >= 0), book_prices - fills[..., None], 0) / 10,
            np.where(book_present, book_prices - market_mean[..., None], 0) / 10,
            ((reference - reference[:, PAIR]) / 10)[..., None],
            ((hands - hands[:, PAIR]) / 5)[..., None],
        ])
    if history_features is not None:
        parts.append(history_features)
    local = np.concatenate(parts, axis=-1)
    shared = np.column_stack((
        time_remaining / 180, cash / 100, np.log1p(np.maximum(cash, 0)) / 5,
        hands.sum(axis=1) / 10,
        elapsed_feature(own_age),
        elapsed_feature(market_age),
    ))
    return local, shared, legal


def shard_arrays(paths, args, cache=None):
    for path in paths:
        if cache is not None and path in cache:
            yield cache[path]
            continue
        table = read_original(path, args.history)
        if len(table):
            arrays = state_features(
                table, history=args.history, relative_prices=args.relative_prices,
                spread_mask=args.spread_mask, detailed_history=getattr(args, "detailed_history", False),
            )
            if cache is not None:
                cache[path] = arrays
            yield arrays


def audit(paths, args):
    counts = np.zeros(len(LABELS), dtype=np.int64)
    violations = np.zeros_like(counts)
    single_take = 0
    for _, _, legal, labels in shard_arrays(paths, args):
        counts += np.bincount(labels, minlength=len(LABELS))
        masked_targets = ~legal[np.arange(len(labels)), labels]
        violations += np.bincount(labels[masked_targets], minlength=len(LABELS))
        single_take += np.sum((labels >= SLOTS) & (legal[:, SLOTS:].sum(axis=1) == 1))
    return {
        "total": int(counts.sum()), "label_counts": dict(zip(LABELS, counts.tolist())),
        "mask_violations": dict(zip(LABELS, violations.tolist())),
        "single_legal_take_rate": single_take / max(1, counts[SLOTS:].sum()),
    }


def build_model(local_dim, shared_dim, args):
    import torch
    from torch import nn

    width = args.width

    class SuitPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.encode = nn.Sequential(nn.Linear(local_dim, width), nn.SiLU(), nn.Linear(width, width))
            context_dim = 3 * width + shared_dim
            if args.paired:
                context_dim += width
            self.score = nn.Sequential(nn.Linear(context_dim, width), nn.SiLU(), nn.Linear(width, 4))
            self.register_buffer("pair", torch.tensor(PAIR))

        def forward(self, local, shared, legal):
            encoded = self.encode(local)
            mean = encoded.mean(dim=1, keepdim=True).expand_as(encoded)
            high = encoded.amax(dim=1, keepdim=True).expand_as(encoded)
            context = [encoded, mean, high, shared[:, None, :].expand(-1, len(SUITS), -1)]
            if args.paired:
                context.append(encoded.index_select(1, self.pair))
            raw = self.score(torch.cat(context, dim=-1))
            logits = raw.reshape(-1, len(SUITS), 2, 2).transpose(1, 2).reshape(-1, len(LABELS))
            if not args.quote_mask:
                legal = torch.cat((torch.ones_like(legal[:, :SLOTS]), legal[:, SLOTS:]), dim=-1)
            return logits.masked_fill(~legal, -torch.inf)

    return SuitPolicy()


def load_policy(checkpoint, device="cpu"):
    """Load a saved action scorer and its feature configuration."""
    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["labels"] != LABELS:
        raise ValueError("The checkpoint uses an incompatible action order.")
    args = argparse.Namespace(**saved["configuration"])
    model = build_model(saved["local_dim"], saved["shared_dim"], args)
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), args


def batches(paths, args, rng=None, cache=None):
    chunk = []
    for arrays in shard_arrays(paths, args, cache):
        chunk.append(arrays)
        if len(chunk) == args.shard_window:
            yield from chunk_batches(chunk, args.batch_size, rng)
            chunk.clear()
    if chunk:
        yield from chunk_batches(chunk, args.batch_size, rng)


def chunk_batches(chunk, size, rng):
    import torch

    arrays = [np.concatenate(parts) for parts in zip(*chunk)]
    indices = rng.permutation(len(arrays[-1])) if rng is not None else np.arange(len(arrays[-1]))
    for start in range(0, len(indices), size):
        yield tuple(torch.from_numpy(array[indices[start:start + size]]) for array in arrays)


def evaluate(model, paths, args, cache=None):
    import torch
    from sklearn.metrics import average_precision_score, f1_score

    model.eval()
    joint_nll = 0
    conditional_nll = np.zeros(2)
    conditional_correct = np.zeros(2)
    conditional_count = np.zeros(2)
    take_metrics = np.zeros(3)
    n = 0
    targets, predictions, scores = [], [], []
    with torch.inference_mode():
        for local, shared, legal, labels in batches(paths, args, cache=cache):
            logits = model(local.to(args.device), shared.to(args.device), legal.to(args.device)).cpu()
            joint = logits.log_softmax(1)
            target_scores = joint.gather(1, labels[:, None]).flatten()
            joint_nll -= target_scores.sum().item()
            pred = joint.argmax(1)
            take = labels >= SLOTS
            probability = joint[:, SLOTS:].logsumexp(1).exp()
            take_metrics += [probability.sum().item(), ((probability - take.float()) ** 2).sum().item(),
                             (probability >= 0.5).sum().item()]
            for kind in range(2):
                select = take == bool(kind)
                group = logits[select, kind * SLOTS:(kind + 1) * SLOTS]
                target_slots = labels[select] % SLOTS
                chosen = group.gather(1, target_slots[:, None]).flatten()
                conditional_nll[kind] += (group.logsumexp(1) - chosen).sum().item()
                conditional_correct[kind] += (group.argmax(1) == target_slots).sum().item()
                conditional_count[kind] += target_slots.numel()
            n += len(labels)
            targets.append(labels.numpy().astype(np.uint8))
            predictions.append(pred.numpy().astype(np.uint8))
            scores.append(probability.numpy())
    target, pred, take_score = map(np.concatenate, (targets, predictions, scores))
    take_fraction = (target >= SLOTS).mean()
    bin_id = np.minimum((take_score * 10).astype(np.int8), 9)
    calibration = sum(
        abs(take_score[bin_id == i].sum() - np.count_nonzero(target[bin_id == i] >= SLOTS))
        for i in range(10)
    ) / n
    return {
        "nll": joint_nll / n, "macro_f1": f1_score(target, pred, labels=np.arange(len(LABELS)),
                                                   average="macro", zero_division=0),
        "accuracy": float(np.mean(target == pred)),
        "take_ap": average_precision_score(target >= SLOTS, take_score),
        "take_fraction": take_fraction, "mean_take_probability": take_metrics[0] / n,
        "take_brier": take_metrics[1] / n, "take_ece_10": calibration,
        "threshold_take_fraction": take_metrics[2] / n, "argmax_take_fraction": float((pred >= SLOTS).mean()),
        "quote_accuracy": conditional_correct[0] / conditional_count[0],
        "quote_nll": conditional_nll[0] / conditional_count[0],
        "take_accuracy": conditional_correct[1] / conditional_count[1],
        "take_nll": conditional_nll[1] / conditional_count[1],
    }


def benchmark(model, validation_paths, args):
    import torch

    model.eval().cpu()
    torch.set_num_threads(1)
    local, shared, legal, _ = next(batches(validation_paths, args))
    decisions = [(local[i:i + 1], shared[i:i + 1], legal[i:i + 1])
                 for i in range(min(512, len(local)))]
    times = []
    with torch.inference_mode():
        for decision in decisions[:64]:
            model(*decision).softmax(1)
        for _ in range(4):
            for decision in decisions:
                start = perf_counter()
                model(*decision).softmax(1)
                times.append((perf_counter() - start) * 1_000_000)
    return {
        "cpu_batch_one_median_us": float(np.median(times)),
        "cpu_batch_one_p95_us": float(np.percentile(times, 95)),
        "cpu_batch_one_samples": len(times),
    }


def train(train_paths, validation_paths, args):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)
    cache = {} if args.cache_features else None
    local, shared, _, _ = next(shard_arrays(train_paths, args, cache))
    local_dim, shared_dim = local.shape[-1], shared.shape[-1]
    model = build_model(local_dim, shared_dim, args).to(args.device)
    del local, shared, _
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr / 10,
    ) if args.cosine_lr else None
    print(json.dumps({"parameters": sum(p.numel() for p in model.parameters())}), flush=True)
    best_nll = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        model.train()
        start = perf_counter()
        total_nll = 0
        count = 0
        shuffled_paths = rng.permutation(np.asarray(train_paths, dtype=object))
        for local, shared, legal, labels in batches(shuffled_paths, args, rng, cache):
            optimizer.zero_grad(set_to_none=True)
            observed_legal = legal.gather(1, labels[:, None]).flatten()
            masked_target = ~observed_legal & ((labels >= SLOTS) | args.quote_mask)
            if masked_target.any():
                raise ValueError("Observed action is masked. Run --audit to check the legality rules.")
            logits = model(local.to(args.device), shared.to(args.device), legal.to(args.device))
            loss = F.cross_entropy(logits, labels.to(args.device))
            loss.backward()
            optimizer.step()
            total_nll += loss.item() * len(labels)
            count += len(labels)
        elapsed = perf_counter() - start
        metrics = evaluate(model, validation_paths, args, cache)
        if metrics["nll"] < best_nll:
            best_nll = metrics["nll"]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            if args.checkpoint:
                config = {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()}
                pending = args.checkpoint.with_name(args.checkpoint.name + ".tmp")
                torch.save({"state_dict": best_state, "configuration": config,
                            "local_dim": local_dim, "shared_dim": shared_dim,
                            "labels": LABELS, "validation": {key: float(value) for key, value in metrics.items()},
                            "epoch": epoch}, pending)
                pending.replace(args.checkpoint)
        print(json.dumps({
            "epoch": epoch, "train_rows": count, "train_nll": total_nll / count,
            "learning_rate": learning_rate,
            "train_seconds": elapsed, "validation_seconds": perf_counter() - start - elapsed, **metrics,
        }), flush=True)
        if scheduler is not None:
            scheduler.step()
    if best_state is not None and args.latency:
        model.load_state_dict(best_state)
        print(json.dumps(benchmark(model, validation_paths, args)), flush=True)
        if args.checkpoint:
            loaded, configuration = load_policy(args.checkpoint)
            local, shared, legal, _ = next(batches(validation_paths, configuration))
            with torch.inference_mode():
                torch.testing.assert_close(loaded(local[:32], shared[:32], legal[:32]),
                                           model(local[:32], shared[:32], legal[:32]))
            print(json.dumps({"checkpoint_reload_verified": str(args.checkpoint)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("augmented_data"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--shard-window", type=int, default=8)
    parser.add_argument("--cache-features", action="store_true",
                        help="Keep decoded features in RAM across epochs.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--cosine-lr", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--detailed-history", action="store_true",
                        help="Add recent per-side prices and the actor's last four actions.")
    parser.add_argument("--relative-prices", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--quote-mask", action="store_true")
    parser.add_argument("--spread-mask", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--latency", action="store_true")
    args = parser.parse_args()
    train_paths = sorted((args.data / "train").glob("*.parquet"))
    validation_paths = sorted((args.data / "validation").glob("*.parquet"))
    if not train_paths or not validation_paths:
        parser.error("Expected train and validation Parquet shards.")
    if min(args.epochs, args.threads, args.batch_size, args.shard_window, args.width) < 1:
        parser.error("Epochs, threads, batch size, shard window, and width must be positive.")
    if args.spread_mask:
        args.quote_mask = True
    if args.detailed_history:
        args.history = True
    if args.audit:
        for name, paths in (("train", train_paths), ("validation", validation_paths)):
            start = perf_counter()
            print(json.dumps({"split": name, **audit(paths, args), "seconds": perf_counter() - start}),
                  flush=True)
    else:
        train(train_paths, validation_paths, args)


if __name__ == "__main__":
    main()
