"""Convert complete Figgie JSONL rounds into pre-action Parquet tables."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from multiprocessing import get_context
from pathlib import Path
import tempfile

if __package__:
    from .collect import ROOT, complete_reveal
else:
    from collect import ROOT, complete_reveal

from figgie_bot.models.common import Suit

SUITS = ("spades", "clubs", "diamonds", "hearts")
SIDES = {"bid": "bid", "offer": "ask"}
QUOTE = "onEventSetTradeValue"
FILL = "onEventCompleteTrade"
CANCEL = "onEventCancelTrade"
CLEAR = "onEventClearTradeValue"


def schema():
    import pyarrow as pa

    fields = {
        "game_id": pa.string(), "round_id": pa.int64(), "bot_id": pa.int64(),
        "bot_name": pa.string(), "seq_id": pa.int64(),
        "common_suit": pa.string(), "goal_suit": pa.string(),
        "timestamp_utc": pa.timestamp("ms", tz="UTC"),
        "round_elapsed_ms": pa.int64(), "time_remaining_s": pa.int64(),
        "ms_since_prev_bot_action": pa.int64(), "ms_since_prev_market_event": pa.int64(),
        **{f"hand_{suit}": pa.int64() for suit in SUITS},
        "cash": pa.int64(),
        "pre_action_cash": pa.int64(), "post_action_cash": pa.int64(),
    }
    for suit in SUITS:
        for side in SIDES.values():
            fields[f"{suit}_{side}_price"] = pa.int64()
            fields[f"{suit}_{side}_seat_id"] = pa.int64()
            fields[f"{suit}_{side}_quote_id"] = pa.string()
        fields[f"{suit}_last_fill_price"] = pa.int64()
        fields[f"{suit}_ms_since_last_fill"] = pa.int64()
    fields.update(
        action_type=pa.string(), action_suit=pa.string(), action_side=pa.string(),
        action_price=pa.int64(), action_quote_id=pa.string(),
        maker_seat_id=pa.int64(), taker_seat_id=pa.int64(),
    )
    return pa.schema(fields.items())


def read_round(path):
    with path.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
        entries = [json.loads(line) for line in stream]
    if header.get("schemaVersion") != 2:
        raise ValueError("expected a schema-2 recording")
    key = header["matchId"], header["round"]
    if any((entry["matchId"], entry["round"]) != key for entry in entries):
        raise ValueError("recording contains entries from another round")
    entries.sort(key=lambda entry: entry["seq"])
    if len({entry["seq"] for entry in entries}) != len(entries):
        raise ValueError("duplicate sequence numbers")
    return key, entries


def quote_fields(quote):
    return quote["price"], quote["seatId"], quote.get("tradeId") or quote.get("tradeid")


def snapshot_book(trade):
    return {
        (suit, side): quote_fields(quote)
        for suit, sides in (trade.get("tradeRow") or {}).items() if suit in SUITS
        for side, quote in sides.items() if side in SIDES and quote and quote.get("seatId") is not None
    }


def observed_book(observation):
    return {
        (suit, side): quote_fields(quote)
        for suit in SUITS for side in SIDES
        if (quote := observation["book"][suit][side]) is not None
    }


def fill_identity(payload):
    return payload["suit"], payload["price"], payload["traderIds"]["buyer"], payload["traderIds"]["seller"]


def gap(now, previous):
    return None if previous is None else round((now - previous).total_seconds() * 1000)


def replay(key, entries, reveal, *, require_observations=False):
    end_state = next(
        (entry["payload"] for entry in reversed(entries) if entry["event"] == "onMatchStateChanged"),
        {},
    )
    trades = [trade for trade in reversed(end_state.get("newTradeHistory", [])) if trade["type"] == "trade"]
    fills = [fill_identity(entry["payload"]) for entry in entries if entry["event"] == FILL]
    if fills != [(t["suit"], t["price"], t["buyer"]["seatId"], t["seller"]["seatId"]) for t in trades]:
        raise ValueError("recorded fills disagree with final trade history")

    hands = {hand["seatId"]: hand["startingHand"].copy() for hand in reveal}
    suit_totals = {suit: sum(hand[suit] for hand in hands.values()) for suit in SUITS}
    if sorted(suit_totals.values()) != [8, 10, 10, 12]:
        raise ValueError(f"revealed starting hands have invalid suit totals: {suit_totals}")
    common_suit = next(suit for suit, count in suit_totals.items() if count == 12)
    goal_suit = Suit.common_suit(Suit(common_suit)).value
    bots = {hand["seatId"] for hand in reveal if hand["isBot"] is True}
    players = trades[0]["players"] if trades else []
    names = {player["seatId"]: player["name"] for player in players}
    cash = {player["seatId"]: player["chipCount"] for player in players}
    if fills:
        _, price, buyer, seller = fills[0]
        cash[buyer] += price
        cash[seller] -= price

    rows = []
    book = {}
    last_fills = {}
    last_actions = {}
    last_market = None
    checkpoints = iter(trades)
    for entry in entries:
        event = entry["event"]
        if event not in (QUOTE, FILL, CANCEL, CLEAR):
            continue
        payload = entry["payload"]
        observation = entry.get("observation")
        pre_action_book = observed_book(observation) if observation is not None else book
        now = datetime.fromisoformat(entry["at"].replace("Z", "+00:00"))
        actor = payload.get("seatId", entry.get("actorSeatId"))
        row = None
        suit = payload.get("suit")
        side = payload.get("type")
        price = payload.get("price")
        quote_id = payload.get("tradeId") or payload.get("tradeid")
        maker = taker = remaining = None
        removed_slot = None
        action = {QUOTE: "quote", FILL: "take", CANCEL: "cancel"}.get(event)
        if event == FILL:
            trade = next(checkpoints)
            # The history captures the book before removing the filled quote.
            historical_book = snapshot_book(trade)
            _, _, buyer, seller = fill_identity(payload)
            filled = next(
                ((book_side, quote) for candidate in (historical_book, pre_action_book)
                 for (book_suit, book_side), quote in candidate.items()
                 if book_suit == suit and quote_id and quote[2] == quote_id),
                None,
            )
            if filled is None:
                raise ValueError(f"filled quote missing from pre-action book at seq {entry['seq']}")
            side, quote = filled
            maker, taker = (buyer, seller) if side == "bid" else (seller, buyer)
            if quote[:2] != (price, maker):
                raise ValueError(f"filled quote disagrees with trade at seq {entry['seq']}")
            actor = taker
            remaining = trade["timestamp"]
            if observation is None and historical_book:
                pre_action_book = historical_book
            pre_action_book[suit, side] = quote
        if event in (CANCEL, CLEAR):
            matches = [
                (slot, quote) for slot, quote in pre_action_book.items()
                if (quote[2] == quote_id if quote_id else (
                    slot[0] == suit and (side is None or slot[1] == side)
                    and (event == CLEAR or quote[1] == actor)
                ))
            ]
            if len(matches) == 1:
                removed_slot, (price, _, quote_id) = matches[0]
                suit, side = removed_slot

        if action and actor in bots:
            if require_observations and observation is None:
                raise ValueError(f"missing pre-action observation at seq {entry['seq']}")
            row = dict(
                game_id=key[0], round_id=key[1], bot_id=actor, bot_name=names.get(actor),
                seq_id=entry["seq"], timestamp_utc=now,
                common_suit=common_suit, goal_suit=goal_suit,
                round_elapsed_ms=observation["roundElapsedMs"] if observation is not None else None,
                time_remaining_s=observation["timeRemainingSeconds"] if observation is not None else remaining,
                ms_since_prev_bot_action=gap(now, last_actions.get(actor)),
                ms_since_prev_market_event=(
                    observation["msSincePrevMarketEvent"] if observation is not None else gap(now, last_market)
                ),
                cash=cash.get(actor),
                pre_action_cash=cash.get(actor),
                action_type=action, action_suit=suit, action_side=SIDES.get(side),
                action_price=price, action_quote_id=quote_id, maker_seat_id=maker, taker_seat_id=taker,
            )
            for card_suit in SUITS:
                row[f"hand_{card_suit}"] = hands[actor][card_suit]
                for raw_side, label in SIDES.items():
                    prefix = f"{card_suit}_{label}"
                    quote = pre_action_book.get((card_suit, raw_side), (None, None, None))
                    row[f"{prefix}_price"], row[f"{prefix}_seat_id"], row[f"{prefix}_quote_id"] = quote
                fill_price, fill_time = last_fills.get(card_suit, (None, None))
                row[f"{card_suit}_last_fill_price"] = fill_price
                row[f"{card_suit}_ms_since_last_fill"] = gap(now, fill_time)
            last_actions[actor] = now

        # Every public event updates the replay, including actions by the learner.
        book = pre_action_book
        if event == QUOTE:
            book[suit, side] = quote_fields(payload)
        elif event == FILL:
            hands[buyer][suit] += 1
            hands[seller][suit] -= 1
            cash[buyer] -= price
            cash[seller] += price
            for player in trade["players"]:
                seat = player["seatId"]
                if hands[seat] != player["currentHand"] or cash[seat] != player["chipCount"]:
                    raise ValueError(f"hand or chip balance disagrees with trade history at seq {entry['seq']}")
            book.clear()  # Figgie removes every resting quote after a fill.
            last_fills[suit] = price, now
        if removed_slot is not None:
            book.pop(removed_slot)
        if row is not None:
            row["post_action_cash"] = cash.get(actor)
            rows.append(row)
        last_market = now

    if any(hands[hand["seatId"]] != hand["currentHand"] for hand in reveal):
        raise ValueError("replayed hands disagree with final reveal")
    return rows


def convert(job):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source, destination, require_observations = job
    try:
        key, entries = read_round(source)
        reveal = next((entry["revealedHands"] for entry in reversed(entries)
                       if entry["event"] == "onRoundEnded" and complete_reveal(entry)), None)
        if reveal is None:
            return "incomplete", 0, source.name
        rows = replay(key, entries, reveal, require_observations=require_observations)
        table = pa.Table.from_pylist(rows, schema=schema())
        with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
            temporary = Path(staging) / destination.name
            pq.write_table(table, temporary, compression="zstd")
            temporary.replace(destination)
        return "converted", len(rows), source.name
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return "error", 0, f"{source.name}: {error}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "formatted_data")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--require-observations", action="store_true",
                        help="Reject rounds with any bot action missing a recorded pre-action observation.")
    args = parser.parse_args()
    if args.workers < 1 or not args.data_dir.is_dir():
        parser.error("--workers must be positive and --data-dir must exist")
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        parser.error("Install PyArrow with uv pip install pyarrow")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(path, args.output / path.with_suffix(".parquet").name, args.require_observations)
            for path in sorted(args.data_dir.glob("*.jsonl")) if path.is_file()]
    counts = dict(converted=0, incomplete=0, error=0)
    total_rows = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for status, rows, detail in pool.map(convert, jobs, chunksize=8):
            counts[status] += 1
            total_rows += rows
            if status != "converted":
                print(f"{status}: {detail}")
    print(f"{counts['converted']} converted, {total_rows:,} action rows, "
          f"{counts['incomplete']} incomplete, {counts['error']} errors.")
    return int(counts["error"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
