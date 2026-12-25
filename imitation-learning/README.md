# Training Figgie opponents from recorded games

The current training loop depends on Chrome and Jane Street’s server to play a full game. A local game engine can reproduce the rules, and behavior cloning can supply the missing opponent policies. Use recorded games to train small models that imitate the Figgie bots, then train a separate strategy bot against those models offline. Live games provide demonstrations and a final check that the learned strategy transfers.

## Collect games in parallel

Use `data_collection/collect.py` to record private Figgie games with three Hard bots per game. The [collector README](data_collection/README.md) covers setup, every command-line option, and how to check recordings and diagnostics.

## Start with one complete round

1. Record from before the opening deal through the final hand reveal. Preserve seat identities, bot identities or types when available, exact timestamps, event order, quote IDs, fills, and the reveal. Check for dropped records, truncation, reconnects, or gaps. The current exports are diagnostic and the strategy snapshots carry only the latest 30 trades. Check what a complete export actually contains before collecting at scale. [Recording protocol](../docs/protocol.md)
2. Start with each seat’s revealed final hand and reverse every confirmed fill. Move one card of the traded suit from buyer to seller. This recovers each opening hand and lets you reconstruct the hand immediately before each decision. Check the opening deal, nonnegative holdings, and conservation of cards.
3. Replay forward to recover the pre-action book and public history. Apply both sides of every fill to holdings and cash. Check that the replay reproduces the revealed hands and scores when score inputs are available. Also spot-check intermediate states against recorded snapshots. Reversing and replaying the same fills can agree at the end even when the source log has a gap.

## Action table columns

Run the converter from the repository root. It processes independent recordings in four worker processes by default and writes Zstandard-compressed Parquet files to the gitignored `formatted_data/` directory.

```sh
uv pip install pyarrow
uv run python imitation-learning/data_collection/format_recordings.py --workers 4
```

`--data-dir` and `--output` override the input and output directories. A complete `data/<name>.jsonl` produces `formatted_data/<name>.parquet`, including any filename suffix used to avoid collisions. Rerunning replaces each successfully converted file atomically. Incomplete reveals are skipped. Replay errors identify the source file and produce a nonzero exit status.

```python
import pandas as pd

actions = pd.read_parquet("formatted_data")
```

Write one row per confirmed bot action from complete rounds. Store the table in Parquet. The observation columns describe what the acting bot knew immediately before the action. For a take, the quote is still on the book and the bot still has its pre-fill hand and cash.

| Columns | Meaning |
| --- | --- |
| `game_id`, `round_id`, `bot_id`, `bot_name`, `seq_id` | Figgie match ID, round number, bot seat ID, bot name when available, and original event sequence number. The row key is `(game_id, round_id, seq_id)`. A seat ID identifies a bot within a match. |
| `common_suit`, `goal_suit` | The suit with 12 cards across the revealed starting hands and the other suit of the same color, respectively. These round-level labels are available after the reveal. Exclude them from action-model inputs to prevent leakage. |
| `timestamp_utc`, `round_elapsed_ms`, `time_remaining_s` | Action timestamp, time since the start of active play, and time remaining in the round when available. |
| `ms_since_prev_bot_action`, `ms_since_prev_market_event` | Gaps since the same bot last acted and since the last public book change or fill. These measure elapsed time between observations. |
| `hand_spades`, `hand_clubs`, `hand_diamonds`, `hand_hearts` | The acting bot’s card counts before the action. |
| `pre_action_cash`, `cash` | The acting bot’s chip balance before the action. Both columns contain the same value. |
| `post_action_cash` | The acting bot’s chip balance immediately after the action. A take applies the trade price, and quotes and cancellations leave the balance unchanged. Round payouts are excluded. Use this column as an outcome in analysis and use pre-action cash for model inputs. |
| `{suit}_{bid_or_ask}_price`, `{suit}_{bid_or_ask}_seat_id`, `{suit}_{bid_or_ask}_quote_id` | Best bid and ask price, owner, and quote ID for each of the four suits. For example, `spades_ask_price`. Leave fields null when that side is empty. |
| `{suit}_last_fill_price`, `{suit}_ms_since_last_fill` | Most recent public fill price and how long ago it traded, for each suit. Leave fields null before the first fill in that suit. |
| `action_type`, `action_suit`, `action_side`, `action_price`, `action_quote_id` | The confirmed action and its applicable fields. Use `quote`, `cancel`, or `take` for `action_type`. Use the affected quote’s side, `bid` or `ask`, for `action_side`. Leave inapplicable fields null. |
| `maker_seat_id`, `taker_seat_id` | Fill participants. Both fields are null for quotes and cancellations. |

If A posts an offer and B buys it, A gets a quote row and B gets a take row. Replay both sides of the fill after emitting the take row. Apply automatic quote removals during replay so later rows see the correct book. Use the reveal to reconstruct the bot’s own hand. Keep other players’ private cards and future events out of its features.

Current recordings attach the public book and countdown to each bot action before Figgie applies it. `round_elapsed_ms` measures countdown time consumed since the collector first observed the active round, in one-second increments. Timer ticks and automatic quote removals update the observation without producing action rows. Opening cash is recovered by reversing the first fill in the public trade history. Bot names and cash are null when a round has no fills.

Older recordings lack those observations. Their between-fill quotes can be stale, their elapsed time is null, and their remaining time is available only on takes. To require observed books and clocks for every action, convert new recordings with `--require-observations` and a fresh output directory.

## Sample waits for a timing model

Keep the action table for analytics and action prediction. Build timing examples from the same replay on a fixed clock, starting with 250 ms intervals during active play. For each bot, capture its observation at the start of each interval. Label the interval `act` if that bot takes any confirmed action before the interval ends and `wait` otherwise. A wait means no action was observed during that interval. The logs give us no direct view of when the bot considered acting.

For example, if A posts a bid at 4.80 s and B takes it at 4.95 s, both A and B get an `act` label for the interval from 4.75 s up to 5.00 s. The other two bots get a `wait` label if they did nothing during that whole interval. The separate take row for B uses the book at 4.95 s, including A’s bid. Keep that exact pre-action state for the action model, since the bid was absent at the start of the timing interval.

Keep every `act` interval and randomly sample a fraction of the `wait` intervals for training. As a starting point, keep one in ten waits and give each retained wait weight 10 if you want the loss to reflect its original frequency. If you sample quiet and active markets at different rates, give each retained wait the inverse of its own sampling probability. Split by whole game before sampling and evaluate on all intervals from held-out games. Check predicted actions per bot per minute and the distribution of gaps between actions so oversampling acts does not make the simulator trade too often.

A timing model answers *will this bot act in the next interval?* An action model answers *given that it acts, what does it do?* Keep the intervals and feature timing consistent between training and simulation. Start with the fixed clock, then check whether a finer clock is needed to reproduce fast reactions to new quotes.

## Check that the opponents are useful for RL

- **Label balance and coverage.** Count actions by type and bot, and look at coverage across matches, phases of the round, and market conditions. Split by whole match before sampling rows. If you subsample waits or weight rare actions during training, check and calibrate the predicted probabilities on held-out matches with natural frequencies. Adjacent rows often share nearly the same state.
- **Game mechanics.** Implement dealing, legal actions, quote updates and cancellations, fills, cash and inventory changes, the clock, and scoring in a headless engine. Reuse the existing market and action types where they fit. Replay recorded events before testing closed-loop play. During simulation, sample from the cloned policy and mask illegal actions. [Market models](../figgie_bot/models/market.py) · [Action models](../figgie_bot/models/actions.py)
- **Full-round behavior.** Compare simulated and held-out real rounds on activity by phase, delays after new quotes, quote lifetimes, spreads, trade volume, and scores. Good one-step predictions can still produce unrealistic games because every simulated action affects the next state. [Ross et al. on distribution shift](https://proceedings.mlr.press/v15/ross11a.html)
- **Transfer.** Train against a mix of learned and scripted opponents so the strategy has to handle several styles of play. Keep the existing Bayesian strategy as a benchmark and compare against the real bots in live games. A policy that consistently wins in simulation may be exploiting a mistake shared by the clones. [Bayesian strategy](../strategies/bayesian_strat.py)

The first milestone is one complete round that yields trustworthy pre-action rows and reproduces the revealed holdings and scores. Then fit a small clone, check its full-round behavior, and use those results to decide what data to collect next.
