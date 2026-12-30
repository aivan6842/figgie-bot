# Figgie Bot · Learning to trade from recorded games

In [Figgie](https://www.figgie.com/how-to-play.html), players trade cards before they know which suit will pay out. Can a bot learn when to accept a trade, post its own price, or wait?

**The trained strategy earned 25.38 chips per simulated round**, compared with 10.99 for a rule-based market maker.

[How it works](#how-it-works) · [Results](#results) · [Training plots](#training-plots) · [Experiments](#experiments) · [Run locally](#run-locally)

## How it works

I recorded games against Figgie’s Hard bots and trained a neural network to imitate their moves. That gave me three opponents to practice against. A second network learned a trading strategy using **Proximal Policy Optimization (PPO)**, a reinforcement learning method.

![Recorded games become 1.45 million training examples. A shared neural network imitates three opponents in each of 25 parallel games. A second network learns to choose trades and estimate future reward.](docs/maker-ppo.png)

A **maker** posts a price and waits for someone to accept it. A **taker** accepts a price already on the table. The trading network starts with a preference for the rule-based maker’s move and learns when to choose differently. It can also pass.

[Game recorder](imitation_learning/data_collection/README.md) · [Opponent network](imitation_learning/experiments/neural.py) · [Trading network](strategies/profit_policy.py) · [Browser integration](docs/usage.md)

## Results

Each strategy played the same 256 simulated starting scenarios twice. We changed how opponents set the **first price** when a suit had no bid or no asking price. Would the strategy still earn more if opponents priced cards differently?

| How opponents set the first price | Rule-based maker | Trained maker | Extra chips per round |
| --- | ---: | ---: | ---: |
| Use the simulator’s built-in rules | +10.99 | **+25.38** | **+14.39** |
| Use a price model trained on recorded quotes | +6.23 | **+20.12** | **+13.89** |

The table shows average profit in chips per round after settlement. The simulator uses a simplified deck and payout system. Performance against live Hard bots remains unmeasured. [Paired results and confidence intervals](imitation_learning/artifacts/strategy_rl/maker-ppo-holdout.json)

## Training plots

The strategy above trained for **15,000 rounds across 150 updates**. Start with the profit plot at the top left. The last plot, “Paired validation profit,” checks the trained strategy against the original trading rules on separate rounds. Higher profit is better.

![Trading profit, learning diagnostics, reward per decision and comparison with the rule-based maker over 150 updates](imitation_learning/artifacts/strategy_rl/maker-ppo-training.png)

<details>
<summary>Longer training runs · 250 and 1,000 updates</summary>

These plots track training progress. The results table uses the 150-update model.

![Maker training through update 250](imitation_learning/artifacts/strategy_rl/maker-ppo-250-training.png)

![Maker training through update 1,000](imitation_learning/artifacts/strategy_rl/maker-ppo-1000-training.png)

</details>

[Training and evaluation guide](imitation_learning/README.md)

## Experiments

| Order | Experiment | What we learned |
| --- | --- | --- |
| 01 | [Price rules, Bayesian estimates and language models](imitation_learning/experiments/README.md#01-live-strategy-baselines) | Connected Python strategies to a live game. |
| 02 | [Decision trees, neural networks and a Transformer](imitation_learning/experiments/README.md#02-action-prediction-and-more-data) | Trading history helped predict the next move, though individual quotes were hard to predict. |
| 03 | [Goal-suit prediction](imitation_learning/experiments/README.md#03-goal-suit-prediction) | A later ablation found **88% late-round accuracy** with public history. |
| 04 | [Testing the imitation bots](imitation_learning/experiments/README.md#04-opponent-model-selection-and-audit) | On recorded validation turns, the model accepted offers 9.34% of the time. The bots did so 9.21% of the time. |
| 05 | [Learning when to accept trades](imitation_learning/experiments/README.md#05-take-only-strategy-learning) | Changing the reward gave little evidence of an advantage over a simple card valuation rule. |
| 06 | [Posting our own prices](imitation_learning/experiments/README.md#06-passive-quoting-and-pricing) | Posting prices earned 9.73 more chips per round than only accepting trades in a separate simulation. |
| 07 | [Maker PPO](imitation_learning/experiments/README.md#07-maker-ppo) | The trained strategy earned more than the fixed trading rules in both pricing tests. |

[Full experiment log, scripts, and metrics](imitation_learning/experiments/README.md)

## Run locally

Install [uv](https://docs.astral.sh/uv/) and use Python 3.10+ and Chrome or Chromium.

```bash
uv sync
uv run python -m figgie_bot --strategy strategies/simple.py
```

Load `browser/` as an unpacked extension in `chrome://extensions`. Open a private Figgie game with bots and leave **Dry run** enabled to inspect decisions.

[Operating guide](docs/usage.md) · [Strategies and PPO checkpoint setup](strategies/README.md) · [Local LLM setup](docs/local-model.md) · [Tests](tests/browser/README.md)
