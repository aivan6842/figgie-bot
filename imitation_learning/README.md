# Imitation learning and strategy training

Run the commands below from the repository root. The opponent model learns from recorded actions. The strategy then trains and evaluates in the local trading sandbox against three seats using one shared frozen opponent service.

## Directory layout

| Directory | Contents |
| --- | --- |
| [data_collection/](data_collection/) | Recorder, replay formatter, and training-set augmentation. |
| [experiments/](experiments/) | All experiment notebooks and scripts, with the [experiment log](experiments/README.md). |
| [strategy_rl/](strategy_rl/) | Sandbox, model serving, strategy training, and evaluation. |
| [artifacts/behavior_cloning/](artifacts/behavior_cloning/) | Opponent checkpoints, validation predictions, metrics, and experiment reports. Learning curve CSVs and plots are written here too. |
| [artifacts/strategy_rl/](artifacts/strategy_rl/) | Strategy checkpoints and their training plots. |
| [../strategies/](../strategies/) | Strategy implementation code, including the sandbox inventory and learned profit policies. |
| `data/`, `formatted_data/`, `augmented_data/` | Gitignored raw recordings, replayed Parquet rows, and partitioned training data at the repository root. |

## Prepare data

| Script | Purpose |
| --- | --- |
| [collect.py](data_collection/collect.py) | Collect private games with Hard bots. Setup and options are in the [collector guide](data_collection/README.md). |
| [clean_incomplete.py](data_collection/clean_incomplete.py) | List incomplete recordings. Use `--delete` to remove them. |
| [format_recordings.py](data_collection/format_recordings.py) | Reconstruct the pre-action hand, cash, book, and market history and write Parquet. |
| [augment_recordings.py](data_collection/augment_recordings.py) | Split by source game and add player and suit permutations with optional timestamp jitter to training. Validation and test contain original examples. Use a fresh output directory when regenerating. |

```sh
uv run python imitation_learning/data_collection/format_recordings.py --workers 4
uv run python imitation_learning/data_collection/augment_recordings.py --workers 4
```

## Train and evaluate the imitation model

| Script or notebook | Purpose |
| --- | --- |
| [neural.py](experiments/neural.py) | Train the shared-suit neural policy used by the opponent server. |
| [trees.py](experiments/trees.py), [quote_baseline.py](experiments/quote_baseline.py) | Benchmark trees and simple quote-frequency baselines. |
| [decision_thresholds.py](experiments/decision_thresholds.py), [decision_hybrid.py](experiments/decision_hybrid.py) | Study take thresholds and neural/tree blends. |
| [evaluate_heldout.py](experiments/evaluate_heldout.py), [behavior_audit.py](experiments/behavior_audit.py) | Measure held-out predictive performance, action frequencies, and sampled behavior. |
| [MLP.ipynb](experiments/MLP.ipynb), [GBDT.ipynb](experiments/GBDT.ipynb), [transformer.ipynb](experiments/transformer.ipynb) | Compare action models. The Transformer adds past book snapshots and fills. |
| [transformer_learning_curve.py](experiments/transformer_learning_curve.py) | Fit the Transformer on different counts of source rounds and export curves and per-epoch CSVs. |
| [Goal-suit notebooks](experiments/) | GBDT, MLP, and Transformer experiments for predicting the revealed goal suit. They share [goal_suit_features.py](experiments/goal_suit_features.py). |
| [goal_suit_ablation.py](experiments/goal_suit_ablation.py) | Compare current hand alone with hand and public market history on the same held-out games. Use `--snapshot-only` for a model with live quotes and the latest fill per suit. Reports log loss and accuracy by clock phase. |

The served policy trains on observed quote and take actions, conditioned on the acting bot's hand, cash, and pre-action market history. It scores legal actions by suit and side, with separate quote and take components. The server samples from those masked probabilities. The sandbox provides quote prices and takes turns in seat order.

```sh
uv run python imitation_learning/experiments/neural.py --device cuda --width 96 \
  --history --detailed-history --spread-mask \
  --checkpoint imitation_learning/artifacts/behavior_cloning/neural-experiment.pt
```

See the [experiment log](experiments/README.md) for the full settings used to produce the selected checkpoint.

## Train and evaluate the strategy

| Script | Purpose |
| --- | --- |
| [server.py](strategy_rl/server.py) | Load one frozen opponent checkpoint and batch requests from concurrent rollouts. |
| [environment.py](strategy_rl/environment.py) | Deal cards, apply quotes and fills, track cash and holdings, and settle each round. |
| [train.py](strategy_rl/train.py) | Train masked PPO with realized, expected, or dense expected-profit rewards. |
| [profit_train.py](strategy_rl/profit_train.py) | Score every legal trade against passing and train a correction to the inventory policy. |
| [evaluate.py](strategy_rl/evaluate.py) | Compare a saved policy with paired baselines using realized and target-averaged profit. |
| [observation.py](strategy_rl/observation.py), [features.py](strategy_rl/features.py), [client.py](strategy_rl/client.py) | Represent market observations, encode features, and call the shared opponent service. |
| [profit_signal.py](strategy_rl/profit_signal.py), [training_plot.py](strategy_rl/training_plot.py) | Calculate counterfactual trade labels and render training plots. |

The four-seat sandbox collects a 50-chip ante from each 350-chip bankroll. A round ends with a payout based on squared holdings of a uniformly chosen hidden suit. PPO learns from rollouts. The counterfactual trainer uses simulator holdings to compute the immediate gain of each legal trade at hypothetical settlement. The deployed model uses its own observation and public history to adjust the inventory policy's estimates.

Start the opponent server in one terminal. It defaults to the [selected width-96 checkpoint](artifacts/behavior_cloning/neural_wide_policy.pt).

```sh
uv run python -m imitation_learning.strategy_rl.server --device cuda
```

Run the trainer in another terminal. This example uses 25 concurrent environments and opens a Qt plot. The trainer saves the checkpoint and PNG under `artifacts/strategy_rl/` by default. Use `--checkpoint` to give each experiment a distinct filename.

```sh
QT_API=PySide6 MPLBACKEND=QtAgg uv run --with pyside6-essentials \
  python -m imitation_learning.strategy_rl.profit_train --envs 25 --device cuda --updates 100
```

The plot includes the immediate training target in chips per decision relative to passing. It shows the target for the greedy learner's choice and the best legal action under simulator holdings. The optimizer fits legal trade targets divided by `--profit-scale` (10 by default). The training profit panel reflects teacher and random actions during exploration. A separate panel compares the greedy policy with the inventory baseline on paired validation rounds, without exploration. The JSON log includes the paired expected-profit difference, its confidence interval, and the fraction of rounds with positive realized profit. Use `--validation-rounds` to adjust the check and `--validate-every` to set its frequency. If a checkpoint beats inventory on these rounds, the highest-scoring one is also saved with a `-best` suffix. Evaluate it on different seeds to estimate its performance.

The experimental `--response-steps 2 --response-samples 2` option labels trades using short simulated continuations. Each candidate and pass use the same rollout seeds, with the shared frozen model supplying opponent responses and the inventory policy making subsequent learner decisions. Labels use expected settlement at the end of each continuation. On 48 paired rounds starting at seed 61000, directly selecting actions from these labels averaged +0.12 expected chips per round, versus +5.75 for public inventory and +6.86 for the immediate full-information selector. This mode costs more opponent inference and remains disabled by default.

```sh
uv run python -m imitation_learning.strategy_rl.evaluate \
  imitation_learning/artifacts/strategy_rl/profit-policy.pt \
  --compare-inventory --rounds 512 --seed 40000
```

Use `evaluate --inventory` to evaluate the standalone inventory policy without a checkpoint. For PPO, use `python -m imitation_learning.strategy_rl.train` and pass `--reward-mode realized`, `expected`, or `dense`. The PPO plot includes mean reward per decision after applying `--reward-scale`. Use `--resume` to continue a PPO checkpoint, and `--no-plot-window` on either trainer for headless runs.

In 512 paired rounds against the frozen opponent, inventory averaged +2.04 target-averaged chips per round versus −14.75 for always-pass. A separate 128-round pilot did not establish an improvement from the learned correction over inventory.

### PPO with passive quotes

With the opponent server running, start quote-capable PPO from the repository root. This example saves a new run with a `-new` suffix. The evaluation commands below use the deployed checkpoint.

```sh
QT_API=PySide6 MPLBACKEND=QtAgg uv run --with pyside6-essentials \
  python -m imitation_learning.strategy_rl.train --maker --envs 25 --device cuda \
  --steps 96 --updates 1000 --reward-mode dense --reward-scale 10 \
  --checkpoint imitation_learning/artifacts/strategy_rl/maker-ppo-1000-new.pt
```

The policy can pass, take an open quote, or post a bid or ask at one of three price offsets. It masks unavailable actions and starts from the inventory-based maker, which takes a positive edge or posts a quote when the estimated gain on a fill exceeds 0.5 chips. PPO learns when to override that choice. The simulator applies actual cash and inventory changes when an opponent fills the learner's order. Dense training rewards track changes in cash plus target-averaged settlement value, and sum to the round's target-averaged profit. The plot includes realized rollout profit, quote action rate, and paired validation profit against the original maker. `--no-plot-window` saves a PNG on headless machines.

The trainer saves a `-best` checkpoint when a validation policy beats the maker in both realized and target-averaged mean profit. It continues to save the latest checkpoint separately. Compare the chosen checkpoint on fresh seeds with both opponent pricing models before making a profitability claim. The second command refits alternate opponent prices from local formatted recordings.

```sh
uv run python -m imitation_learning.strategy_rl.evaluate \
  imitation_learning/artifacts/strategy_rl/maker-ppo-1000.pt --rounds 1024 --seed 500000

uv run python -m imitation_learning.experiments.sandbox_quote_price_stress \
  --policy imitation_learning/artifacts/strategy_rl/maker-ppo-1000.pt \
  --rounds 512 --seed 600000 \
  --output imitation_learning/artifacts/strategy_rl/maker-ppo-price-stress.json
```

## Start with one complete round

1. Record from before the opening deal through the final hand reveal. Preserve seat identities, bot identities or types when available, exact timestamps, event order, quote IDs, fills, and the reveal. Check for dropped records, truncation, reconnects, or gaps. The current exports are diagnostic and the strategy snapshots carry only the latest 30 trades. Check what a complete export actually contains before collecting at scale. [Recording protocol](../docs/protocol.md)
2. Start with each seat’s revealed final hand and reverse every confirmed fill. Move one card of the traded suit from buyer to seller. This recovers each opening hand and lets you reconstruct the hand immediately before each decision. Check the opening deal, nonnegative holdings, and conservation of cards.
3. Replay forward to recover the pre-action book and public history. Apply both sides of every fill to holdings and cash. Check that the replay reproduces the revealed hands and scores when score inputs are available. Also spot-check intermediate states against recorded snapshots. Reversing and replaying the same fills can agree at the end even when the source log has a gap.

## Action table columns

Run the converter from the repository root. It processes independent recordings in four worker processes by default and writes Zstandard-compressed Parquet files to the gitignored `formatted_data/` directory.

```sh
uv run python imitation_learning/data_collection/format_recordings.py --workers 4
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

