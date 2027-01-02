# Figgie Bot · Learning to Trade

In [Figgie](https://www.figgie.com/how-to-play.html), players trade cards before they know which suit will pay out. Can a bot learn when to accept a trade, post its own price, or wait?

I trained the original strategy for **1,000 updates across 100,000 simulated rounds** against three imitation bots.

[How it works](#how-it-works) · [Results](#results) · [Training plots](#training-plots) · [Experiments](#experiments) · [Live deployment](#live-deployment)

## How it works

**Imitation learning.** I collected 1,452,916 training examples from games with Hard bots. Swapping suits and player seats gave me seven variations per example, for **11,623,328 examples** in the Transformer experiments. The final opponent network trained on the original 1.45 million moves. [Dataset breakdown](imitation_learning/experiments/README.md#evaluation)

**Why imitate the bots?** My Proximal Policy Optimization (PPO) trainer needs opponents to generate practice games. On each opponent turn, the sampler uses the imitation network’s probabilities to draw a legal move. This lets me run 25 games in parallel with one shared opponent model.

![Imitation learning predicts which trade a bot would make. In simulated games, the trading network uses market history, possible prices and a suggested move to choose an action and predict future reward.](docs/maker-ppo.png)

**One trading network, two outputs.** The actor scores moves. It can post a price (make), accept an existing price (take), or pass. The critic estimates the reward still to come. PPO uses that estimate to learn which moves worked better than expected. During live play, only the actor’s scores determine the move.

[Game recorder](imitation_learning/data_collection/README.md) · [Opponent network](imitation_learning/experiments/neural.py) · [Trading network](strategies/profit_policy.py) · [Browser integration](docs/usage.md)

## Live deployment

I trained the strategy on a GPU. The live adapter can run it on a CPU or an NVIDIA GPU. The Chrome extension sends each market update to a local Python worker, which picks the highest-scoring legal move. The three opponents are Figgie’s own Hard bots, so the imitation server can stay offline.

![The live game sends events through Chrome to the local strategy. The strategy returns a decision, and the extension submits orders when live mode is enabled.](docs/live-play.png)

### Run the strategy in a private game

First [train a new maker checkpoint](imitation_learning/README.md#ppo-with-passive-quotes) with the corrected rules. Run these commands from the repository root with [uv](https://docs.astral.sh/uv/). For CPU inference, replace `cuda` with `cpu`.

```bash
uv sync
FIGGIE_PPO_CHECKPOINT=imitation_learning/artifacts/strategy_rl/maker-ppo-figgie.pt \
  uv run python -m figgie_bot --strategy strategies/maker_ppo.py --device cuda
```

1. In `chrome://extensions`, enable **Developer mode**, choose **Load unpacked**, and select [browser/](browser/).
2. Start a private [Figgie game](https://www.figgie.com/play/) with three Hard bots. Leave **Dry run** checked to preview decisions.
3. Uncheck **Dry run** to submit orders. Each new round or reconnection switches back to preview mode.

## Results

The [1,000-update training plot](#training-plots) tracks profit against the rule-based maker during training. I also tested an earlier checkpoint on 256 separate simulated rounds under two pricing rules. [Earlier benchmark and confidence intervals](imitation_learning/experiments/README.md#07-maker-ppo)

These historical results used a simplified deck and payout. The corrected simulator uses the standard four-player deal and settlement, with fixed turn order and simulated opponents. Live performance still needs separate evaluation.

## Training plots

The top-left plot shows chips earned per round. The final plot compares the learned strategy with the original trading rules on separate validation rounds.

![Maker training through update 1,000](imitation_learning/artifacts/strategy_rl/maker-ppo-1000-training.png)

[Training and evaluation guide](imitation_learning/README.md)

## Experiments

| Order | Experiment | What I learned |
| --- | --- | --- |
| 01 | [Price rules, Bayesian estimates and language models](imitation_learning/experiments/README.md#01-live-strategy-baselines) | Connected Python strategies to a live game. |
| 02 | [Decision trees, neural networks and a Transformer](imitation_learning/experiments/README.md#02-action-prediction-and-more-data) | Trading history helped predict the next move, though individual quotes were hard to predict. |
| 03 | [Goal-suit prediction](imitation_learning/experiments/README.md#03-goal-suit-prediction) | A later ablation found **88% late-round accuracy** with public history. |
| 04 | [Testing the imitation bots](imitation_learning/experiments/README.md#04-opponent-model-selection-and-audit) | On recorded validation turns, the model accepted offers 9.34% of the time. The bots did so 9.21% of the time. |
| 05 | [Learning when to accept trades](imitation_learning/experiments/README.md#05-take-only-strategy-learning) | Changing the reward gave little evidence of an advantage over a simple card valuation rule. |
| 06 | [Posting my own prices](imitation_learning/experiments/README.md#06-passive-quoting-and-pricing) | Posting prices earned 9.73 more chips per round than only accepting trades in a separate simulation. |
| 07 | [Maker PPO](imitation_learning/experiments/README.md#07-maker-ppo) | The trained strategy earned more than the fixed trading rules in both pricing tests. |

[Full experiment log, scripts, and metrics](imitation_learning/experiments/README.md)

[Operating guide](docs/usage.md) · [Strategies and PPO checkpoint setup](strategies/README.md) · [Local LLM setup](docs/local-model.md) · [Tests](tests/browser/README.md)
