"""Build pre-action market inputs for the goal-suit notebooks."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BOOK_HISTORY = 16
FILL_HISTORY = 8
features = [
    "time_remaining_s",
    'hand_spades',
    'hand_clubs',
    'hand_diamonds',
    'hand_hearts',
    'cash',
    'spades_bid_price',
    'spades_ask_price',
    'hearts_bid_price',
    'hearts_ask_price',
    'clubs_bid_price',
    'clubs_ask_price',
    'diamonds_bid_price',
    'diamonds_ask_price',
    "spades_last_fill_price",
    "hearts_last_fill_price",
    "clubs_last_fill_price",
    "diamonds_last_fill_price",
    "diamonds_ms_since_last_fill",
    "hearts_ms_since_last_fill",
    "spades_ms_since_last_fill",
    "clubs_ms_since_last_fill",
]
book_columns = [name for name in features if name.endswith(("_bid_price", "_ask_price"))]
owner_columns = [name.removesuffix("_price") + "_seat_id" for name in book_columns]
trade_seat_columns = ["maker_seat_id", "taker_seat_id"]
SUITS = list(dict.fromkeys(name.split("_")[0] for name in book_columns))
round_columns = ["game_id", "round_id"]
order_cols = round_columns + ["seq_id"]
goal_columns = (
    features + order_cols + owner_columns + trade_seat_columns
    + ["goal_suit", "timestamp_utc", "bot_id", "action_type", "action_suit", "action_side", "action_price"]
)
seat_categories = np.eye(4, dtype=np.float32)


def relative_seats(seats, actor):
    offsets = (seats - actor) % 4
    encoded = seat_categories[offsets] * (seats >= 0)[..., None]
    return encoded.reshape(*seats.shape[:-1], seats.shape[-1] * 4)


class GoalSuitFeatures:
    """Encode the action transformer's market inputs using strictly earlier history."""

    def __init__(self, df, train_ids):
        current = df[features].fillna(-1)
        scaler = StandardScaler().fit(current.iloc[train_ids])
        self.current_features = scaler.transform(current).astype(np.float32)
        del current

        # Retain the parquet row order for the split and sort separately for history.
        self.ordered_ids = ordered_ids = df.loc[:, order_cols].sort_values(order_cols).index.to_numpy()
        self.ordered_positions = ordered_positions = np.empty(len(df), dtype=np.int64)
        ordered_positions[ordered_ids] = np.arange(len(df))

        round_keys = df[round_columns].iloc[ordered_ids]
        round_boundary = round_keys.ne(round_keys.shift()).any(axis=1).to_numpy()
        self.round_starts = np.maximum.accumulate(np.where(round_boundary, np.arange(len(df)), 0))
        self.timestamps_ms = (
            df["timestamp_utc"].to_numpy(dtype="datetime64[ms]").astype(np.int64)[ordered_ids]
        )

        # Standard recordings use seat IDs 0–3. Keep missing seats distinct from self.
        self.actor_seats = actor_seats = df["bot_id"].to_numpy(dtype=np.int8)
        self.quote_owners = df[owner_columns].fillna(-1).to_numpy(dtype=np.int8)
        self.bid_slots = bid_slots = np.array([name.endswith("_bid_price") for name in book_columns])
        self.raw_book = df[book_columns].fillna(-1).to_numpy(dtype=np.int16)
        self.raw_cash = df["cash"].fillna(0).to_numpy(dtype=np.int32)
        hand_columns = ["hand_" + name.split("_")[0] for name in book_columns]
        self.raw_hands = df[hand_columns].to_numpy(dtype=np.int8)
        # Compute per-seat, per-suit bid peaks from earlier recorded quote actions.
        bid_columns = np.flatnonzero(bid_slots)
        slots = {name.removesuffix("_price"): i for i, name in enumerate(book_columns)}
        action_slots = df["action_suit"].str.cat(df["action_side"], sep="_").map(slots)
        self.ordered_slots = ordered_slots = action_slots.fillna(-1).to_numpy(dtype=np.int8)[ordered_ids]
        self.is_quote = is_quote = df["action_type"].eq("quote").to_numpy()[ordered_ids]
        self.ordered_actors = ordered_actors = actor_seats[ordered_ids]
        ordered_prices = df["action_price"].fillna(0).to_numpy(dtype=np.int64)[ordered_ids]
        # Encode the round in the running maximum so it resets at each boundary.
        max_price = max(99, ordered_prices.max())
        round_offsets = np.cumsum(round_boundary, dtype=np.int64) * (max_price + 1)
        self.peak_bids = np.zeros((len(df), 4, len(SUITS)), dtype=np.min_scalar_type(max_price))
        for seat in range(4):
            for suit, slot in enumerate(bid_columns):
                bids = np.where((ordered_actors == seat) & is_quote & (ordered_slots == slot), ordered_prices, 0)
                peaks = np.maximum.accumulate(round_offsets + bids)
                self.peak_bids[1:, seat, suit] = np.where(
                    round_boundary[1:], 0, peaks[:-1] - round_offsets[:-1]
                )

        # Map bid and ask slots for the same suit to a shared suit index.
        self.slot_suits = np.array([SUITS.index(name.split("_")[0]) for name in book_columns])

        book_indices = [features.index(name) for name in book_columns]
        self.book_features = self.current_features[np.ix_(ordered_ids, book_indices)]
        self.book_offsets = np.arange(BOOK_HISTORY, 0, -1)
        self.fill_offsets = np.arange(FILL_HISTORY, 0, -1)

        is_fill = df["action_type"].eq("take").to_numpy()
        fill_positions = np.flatnonzero(is_fill[ordered_ids])
        fill_columns = ["action_price", "action_suit", "action_side", *trade_seat_columns]
        fill_rows = df[fill_columns].iloc[ordered_ids[fill_positions]]
        fill_seats = fill_rows[trade_seat_columns].fillna(-1).to_numpy(dtype=np.int8)
        train_fill_ids = train_ids[is_fill[train_ids]]
        fill_kinds = pd.get_dummies(pd.DataFrame({
            "action_suit": pd.Categorical(fill_rows["action_suit"], categories=sorted(SUITS)),
            "action_side": pd.Categorical(fill_rows["action_side"], categories=["ask", "bid"]),
        }), dtype=np.float32)
        if len(train_fill_ids):
            fill_price_scaler = StandardScaler().fit(df[["action_price"]].iloc[train_fill_ids])
            fill_prices = fill_price_scaler.transform(fill_rows[["action_price"]]).astype(np.float32)
        else:
            fill_prices = fill_rows[["action_price"]].to_numpy(dtype=np.float32)
        fill_features = np.column_stack((fill_prices, fill_kinds.to_numpy()))

        # A sentinel row lets the same indexing handle datasets with no recorded fills.
        self.fill_positions = np.insert(fill_positions, 0, -1)
        self.fill_features = np.pad(fill_features, ((1, 0), (0, 0)))
        self.fill_seats = np.pad(fill_seats, ((1, 0), (0, 0)), constant_values=-1)

    def time_gap(self, target_positions, history_positions):
        elapsed_ms = self.timestamps_ms[target_positions, None] - self.timestamps_ms[history_positions]
        return np.log1p(np.maximum(elapsed_ms, 0) / 1000).astype(np.float32)[..., None]

    def batch(self, row_ids):
        ids = np.asarray(row_ids, dtype=np.int64)
        positions = self.ordered_positions[ids]
        starts = self.round_starts[positions, None]

        book_positions = positions[:, None] - self.book_offsets
        book_padding = book_positions < starts
        book_positions = np.maximum(book_positions, 0)
        book = np.concatenate(
            (
                self.book_features[book_positions],
                relative_seats(self.quote_owners[self.ordered_ids[book_positions]], self.actor_seats[ids, None, None]),
                self.time_gap(positions, book_positions),
            ), axis=-1
        )
        book[book_padding] = 0

        # searchsorted excludes a fill at the current target row.
        fill_indices = np.searchsorted(self.fill_positions, positions)[:, None] - self.fill_offsets
        safe_fill_indices = np.maximum(fill_indices, 0)
        previous_fills = self.fill_positions[safe_fill_indices]
        fill_padding = (fill_indices < 1) | (previous_fills < starts)
        fills = np.concatenate(
            (
                self.fill_features[safe_fill_indices],
                relative_seats(self.fill_seats[safe_fill_indices], self.actor_seats[ids, None, None]),
                self.time_gap(positions, np.maximum(previous_fills, 0)),
            ), axis=-1
        )
        fills[fill_padding] = 0

        padding = np.column_stack((book_padding, fill_padding, np.zeros(len(ids), dtype=bool)))
        relative_order = (self.actor_seats[ids, None] + np.arange(4)) % 4
        relative_peaks = self.peak_bids[positions[:, None], relative_order].reshape(len(ids), -1)
        recent_slots = self.ordered_slots[book_positions]
        recent_suits = self.slot_suits[recent_slots]
        recent_seats = (self.ordered_actors[book_positions] - self.actor_seats[ids, None]) % 4
        recent_quotes = ~book_padding & self.is_quote[book_positions] & (recent_slots >= 0)
        quote_counts = np.zeros((len(ids), 4, len(SUITS)), dtype=np.float32)
        rows, events = np.nonzero(recent_quotes)
        np.add.at(quote_counts, (rows, recent_seats[rows, events], recent_suits[rows, events]), 1)

        current = np.concatenate((
            self.current_features[ids],
            relative_seats(self.quote_owners[ids], self.actor_seats[ids, None]),
            np.log1p(relative_peaks.astype(np.float32)),
            np.log1p(quote_counts.reshape(len(ids), -1)),
        ), axis=-1)
        owners = self.quote_owners[ids]
        cash = self.raw_cash[ids, None]
        hands = self.raw_hands[ids]
        prices = self.raw_book[ids]
        can_take = (owners >= 0) & (owners != self.actor_seats[ids, None]) & np.where(
            self.bid_slots, hands > 0, cash >= prices
        )

        return (
            np.column_stack((current, can_take)),
            book,
            fills,
            padding,
        )

    def flat_batch(self, row_ids):
        current, book, fills, padding = self.batch(row_ids)
        rows = len(current)
        return np.column_stack((
            current, book.reshape(rows, -1), fills.reshape(rows, -1), padding[:, :-1],
        ))
