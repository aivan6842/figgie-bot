# Imitation learning and strategy training

Run the commands below from the repository root. The opponent model learns from recorded actions. The strategy then trains and evaluates in the local trading sandbox against three seats using one shared frozen opponent service. I can then [fine-tune the policy in private games](#fine-tune-ppo-in-private-games).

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
| [train.py](strategy_rl/train.py) | Train masked PPO with terminal profit or changes in settlement value. |
| [profit_train.py](strategy_rl/profit_train.py) | Score every legal trade against passing and train a correction to the inventory policy. |
| [evaluate.py](strategy_rl/evaluate.py) | Compare a saved policy with paired baselines using profit in chips. |
| [observation.py](strategy_rl/observation.py), [features.py](strategy_rl/features.py), [client.py](strategy_rl/client.py) | Represent market observations, encode features, and call the shared opponent service. |
| [profit_signal.py](strategy_rl/profit_signal.py), [training_plot.py](strategy_rl/training_plot.py) | Calculate counterfactual trade labels and render training plots. |

Each player starts with 350 chips and pays 50 into the pot. The simulator deals ten cards per player from suits of size 8, 10, 10 and 12. The other suit of the same color as the 12-card suit is the goal. Each goal card pays 10 chips. The players with the most goal cards split the rest of the pot. A trade cancels every open quote. [Figgie rules](https://www.figgie.com/how-to-play.html)

I kept the original schedule for comparison. The three opponents move in order before each of the learner’s 24 decisions. This compresses four minutes into a fixed sequence. Live bots can act at any time.

Start the opponent server in one terminal. It defaults to the [selected width-96 checkpoint](artifacts/behavior_cloning/neural_wide_policy.pt).

```sh
uv run python -m imitation_learning.strategy_rl.server --device cuda
```

For the separate counterfactual experiment, run the trainer in another terminal. Skip to [maker PPO](#ppo-with-passive-quotes) to train the live strategy. This example uses 25 concurrent environments and opens a Qt plot. The trainer saves the checkpoint and PNG under `artifacts/strategy_rl/` by default. Use `--checkpoint` to give each experiment a distinct filename.

```sh
QT_API=PySide6 MPLBACKEND=QtAgg uv run --with pyside6-essentials \
  python -m imitation_learning.strategy_rl.profit_train --envs 25 --device cuda --updates 100
```

The plot includes the immediate training target in chips per decision relative to passing. It shows the target for the greedy learner's choice and the best legal action under simulator holdings. The optimizer fits legal trade targets divided by `--profit-scale` (10 by default). The training profit panel reflects teacher and random actions during exploration. A separate panel compares the greedy policy with the inventory baseline on paired validation rounds, without exploration. The JSON log includes the paired realized-profit difference, its confidence interval, and the fraction of rounds with positive realized profit. Use `--validation-rounds` to adjust the check and `--validate-every` to set its frequency. If a checkpoint beats inventory on these rounds, the highest-scoring one is also saved with a `-best` suffix. Evaluate it on different seeds to estimate its performance.

The experimental `--response-steps 2 --response-samples 2` option labels trades using short simulated continuations. Each candidate and pass use the same rollout seeds, with the shared frozen model supplying opponent responses and the inventory policy making subsequent learner decisions. Labels use expected settlement at the end of each continuation. Under the previous rules, on 48 paired rounds starting at seed 61000, directly selecting actions from these labels averaged +0.12 expected chips per round, versus +5.75 for public inventory and +6.86 for the immediate full-information selector. This mode costs more opponent inference and remains disabled by default.

```sh
uv run python -m imitation_learning.strategy_rl.evaluate \
  imitation_learning/artifacts/strategy_rl/profit-figgie.pt \
  --compare-inventory --rounds 512 --seed 40000
```

Use `evaluate --inventory` to evaluate the standalone inventory policy without a checkpoint.

### PPO with passive quotes

Start fresh with the opponent server above. The old 1,000-update checkpoint and plots describe the previous simulator. The corrected policy has new inputs and a separate filename.

```sh
QT_API=PySide6 MPLBACKEND=QtAgg uv run --with pyside6-essentials \
  python -m imitation_learning.strategy_rl.train --maker --envs 25 --device cuda \
  --steps 96 --horizon 24 --updates 1000 --reward-mode dense --reward-scale 10 --gamma 1 \
  --checkpoint imitation_learning/artifacts/strategy_rl/maker-ppo-figgie.pt
```

For a history-based Transformer run, add `--architecture transformer --prior-start 5 --prior-end 0 --prior-decay-updates 750` and change the checkpoint filename to `maker-transformer-decay.pt`. To isolate the effect of attention, repeat with `--architecture mlp` and a separate checkpoint. The default is an MLP with a fixed bonus of 5.

The Transformer uses the current market state and up to 32 recent trades. Each trade includes suit, buyer, seller, price and age. Two four-head attention layers feed the actor and critic. Both architectures see the maker’s recommendation. The extra score for that move falls linearly from update 1 through update 750 and stays at zero for the last 250 updates. The validation plot tracks how often the greedy policy agrees with the maker. Evaluation and live play restore the architecture and current bonus automatically.

The policy can pass, take an open quote or post a bid or ask at one of three price offsets. It estimates goal probabilities from observable information. Only the simulator uses the hidden goal to score the round.

Dense rewards track the change in what the learner would earn if the round ended now. Before scaling, the rewards sum to final cash after settlement minus 350. Use `--reward-mode realized` to pay only at the end. The plot tracks rollout profit and validation profit against the rule-based maker. Use `--no-plot-window` to save a PNG without opening a window.

Evaluate the latest checkpoint on fresh rounds. The second command refits alternate opponent prices from local formatted recordings.

```sh
uv run python -m imitation_learning.strategy_rl.evaluate \
  imitation_learning/artifacts/strategy_rl/maker-ppo-figgie.pt --rounds 1024 --seed 500000

uv run python -m imitation_learning.experiments.sandbox_quote_price_stress \
  --policy imitation_learning/artifacts/strategy_rl/maker-ppo-figgie.pt \
  --rounds 512 --seed 600000 \
  --output imitation_learning/artifacts/strategy_rl/maker-ppo-figgie-price-stress.json
```

## Fine-tune PPO in private games

I start with a maker PPO checkpoint trained against the imitation bots. [The live trainer](strategy_rl/live_train.py) loads its actor, critic, architecture, current maker bonus and reward scale. Fresh live runs use Adam at `5e-5`. Resuming keeps the saved rate unless I pass `--learning-rate 5e-5` or another value. The live log records the effective rate. It keeps the bonus fixed throughout live training, so a checkpoint from the end of the decay schedule starts with no bonus.

**This command submits real orders in private Standard games with three Hard bots.** [Playwright](strategy_rl/live_browser.py) signs in as a guest in a fresh browser for each game. It uses the existing browser adapter directly. No extension, imitation server or separate strategy server is needed.

Start with a small run using installed Chrome. For bundled Chromium, run `uv run --with playwright playwright install chromium` once and omit `--channel chrome`. Add `--headed` to watch the games.

```sh
QT_API=PySide6 MPLBACKEND=QtAgg uv run --with playwright --with pyside6-essentials \
  python -m imitation_learning.strategy_rl.live_train \
  --pretrained imitation_learning/artifacts/strategy_rl/maker-transformer-decay.pt \
  --channel chrome --device cuda --workers 2 --games-per-update 4 --updates 1
```

One model samples actions for all workers, with separate trade histories. By default it checks each game about once a second. The weights stay fixed during collection. After collection, PPO computes advantages separately for each verified game and runs two optimization epochs. Training profit reflects sampled actions. The deployed strategy picks the highest-scoring legal action.

[Reward verification](strategy_rl/live_rewards.py) requires the opening and final hands of all four seats. I replay every fill, check decision snapshots against the replay and verify all four payouts. Only then do I calculate changes in cash plus the settlement value of the hand. Buying a non-goal card at 4 and reselling at 7 contributes 3 chips, counted once. Rewards sum to final profit after the ante. Use `--reward-mode realized` for terminal profit only.

- Missing reveals, unreconciled fills, disconnects, timeouts and inconsistent snapshots invalidate the whole game. Rounds with no trades lack the player mapping needed for verification and are also excluded.
- A stale order rejected locally before submission is removed from the trajectory. A submitted quote can legitimately go unfilled.
- Each failed game gets two additional attempts by default. Adjust `--retries`, `--retry-delay`, `--round-timeout` or `--game-timeout` as needed. If only some games succeed, training uses those games. If every attempt fails, the trainer stops without changing the last saved model.
- Each completed update saves `maker-live.pt` atomically under `imitation_learning/artifacts/strategy_rl/live/`. The JSONL log lists accepted recordings. The PNG is saved on exit. Interrupted batches are discarded. Use `--no-plot-window` for headless training.

### Reuse verified games for imitation learning

The trainer keeps the original per-attempt recordings and publishes each verified game to `data/live-<id>.jsonl` as soon as it passes replay checks. These files use the collector’s schema-2 JSONL format. The identifier comes from the match and round, so re-exporting the same recording creates no extra examples. Learner trades and quotes help reconstruct the book, hands and balances. Only the three Hard bots supply imitation labels.

Run `uv run python imitation_learning/data_collection/format_recordings.py --workers 4` to include these games in the next Parquet conversion. To keep active games separate, pass the same `--data-dir` to the trainer and formatter. Use `--no-export` to keep only the private archive. If publishing fails, PPO can still use the verified game. The update log pairs each original recording with its export path or `null`.

### Resume live training

Continue to 20 total live updates and set the learning rate explicitly for older checkpoints.

```sh
QT_API=PySide6 MPLBACKEND=QtAgg uv run --with playwright --with pyside6-essentials \
  python -m imitation_learning.strategy_rl.live_train \
  --resume imitation_learning/artifacts/strategy_rl/live/maker-live.pt --updates 20 --learning-rate 5e-5
```

For greedy deployment, point `FIGGIE_PPO_CHECKPOINT` at the live checkpoint in the [deployment command](../README.md#live-deployment). Keep a separate evaluation record before comparing against the original policy. Failed games can affect which rounds enter the training statistics.

### Offline live-training tests

This test command uses installed Chrome with all game requests intercepted by a local fixture. It also exercises PPO updates and resumption with mock games.

```sh
FIGGIE_BROWSER_TESTS=1 uv run --with playwright python -m unittest \
  tests.test_live_browser tests.test_live_rewards tests.test_live_training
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

