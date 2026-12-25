# Figgie Bot

**A real-time trading bot for Figgie, with Bayesian and LLM-based strategies.**

Figgie is a multiplayer card-trading game where players infer hidden card values from their hands and public trades. This project connects the browser game to Python strategies, turning live market events into trading decisions.

[Strategies](strategies/README.md) · [Operating guide](docs/usage.md) · [Local model setup](docs/local-model.md)

## What was built

- **Live game integration:** a Chrome extension captures market events, builds state snapshots, and submits orders through the game client.
- **Cancellable strategy execution:** a local Python server stops obsolete computations when the market changes and preserves strategy state through validated checkpoints.
- **Bayesian inference:** tracks 12 possible deck configurations and samples opponent hands to value trades by expected end-of-round payout.
- **LLM decisions:** supports structured trading actions through OpenAI or a persistent local llama.cpp server.
- **Execution controls:** dry-run mode, quote validation, and paced order submission help inspect decisions before enabling live trading.

**Stack:** Python · JavaScript · Chrome Extensions · Pydantic · NumPy · SciPy

## How it works

```mermaid
flowchart LR
    G[Figgie game] -->|Market events| E[Chrome extension]
    E -->|State snapshot| S[Local Python server]
    S --> P[Strategy worker]
    P -->|Validated actions| E
    E -->|Orders in live mode| G
```

Strategies receive typed, immutable market state and return buy, sell, quote, or cancel actions. New market updates cancel outdated work; only current, valid decisions commit changes to the strategy's saved state.

## Strategies

| Strategy | Approach |
| :--- | :--- |
| [Observe](strategies/observe.py) | Default; records market state without trading. |
| [Threshold](strategies/simple.py) | Simple baseline: buy offers ≤ 3 chips, sell into bids ≥ 10. |
| [Bayesian](strategies/bayesian_strat.py) | Updates beliefs from trade history and evaluates expected payout. |
| [Model-driven](strategies/agentic.py) | Requests one structured decision per snapshot from a hosted or local LLM. |

This is an experimental platform; trading performance has not been benchmarked. The Bayesian strategy uses a simplified opponent price model, and slow model responses can become obsolete before execution.

## Run the project

Requires [uv](https://docs.astral.sh/uv/), Python 3.10+, and Chrome/Chromium. From the repository root:

```bash
uv sync
uv run python -m figgie_bot
```

1. Open `chrome://extensions`, enable **Developer mode**, and select **Load unpacked** → this repository's `browser/` directory.
2. Open [Figgie](https://www.figgie.com/play/) and enter a private game with bots. Keep the Python server running; the extension connects automatically during an active round.
3. Start in **Dry run** to inspect decisions. The default strategy never trades; select a strategy to generate orders:

```bash
uv run python -m figgie_bot --strategy strategies/simple.py
```

Stop the existing server before changing strategies. Uncheck **Dry run** only when ready to submit live orders. See the [operating guide](docs/usage.md) for custom strategies, recordings, and troubleshooting, or the [local model guide](docs/local-model.md) for GPU inference setup.

## Train in the trading sandbox

Each seat starts with 350 chips and antes 50. At settlement the pool is split in proportion to squared holdings of a single uniformly selected hidden suit. The learner can pass or take an executable bid or ask. The three opponents sample actions from one frozen imitation checkpoint and set quotes using sandbox pricing based on the public book and recent fills.

Start the shared service from the repository root:

```bash
uv run python -m strategy_rl.server --checkpoint imitation-learning/experiments/neural_wide_policy.pt
```

In a second terminal, run a short smoke test with three parallel environments:

```bash
uv run python -m strategy_rl.train --envs 3 --horizon 4 --steps 6 --updates 2 --checkpoint /tmp/ppo-policy.pt
uv run python -m strategy_rl.evaluate /tmp/ppo-policy.pt --rounds 8 --seed 10000
```

The PPO trainer prints recent realized profit and PPO metrics. Evaluation compares the checkpoint with always-pass, uniformly random legal actions, and a fixed-price heuristic on paired round seeds. It reports realized profit and profit averaged over the four possible target suits.

To train directly on per-trade expected profit, run the counterfactual trainer. At each decision it labels every legal trade using the simulator's holdings. The learned policy starts from the public inventory policy and learns a correction to its trade values using only its own observation and public history. The predicted gain is relative to passing if settlement occurred immediately.

```bash
uv run python -m strategy_rl.profit_train --envs 8 --updates 100 --checkpoint profit-policy.pt
uv run python -m strategy_rl.evaluate profit-policy.pt --compare-inventory --rounds 500 --seed 10000
```

Both trainers open a plot when Matplotlib has an interactive backend and save the final training plot as PNG. Run the standalone inventory policy benchmark with `uv run python -m strategy_rl.evaluate --inventory --rounds 500 --seed 10000`. It estimates trade value from the learner's holdings and public fills and requires no checkpoint.

In 512 paired rounds starting at seed 30000 against the frozen opponent, the inventory policy averaged +2.04 target-averaged chips per round (95% CI +1.26 to +2.82), versus −14.75 for always-pass. Its realized mean was +0.98 (95% CI −5.00 to +6.95). In a separate 128-round pilot the learned correction and the inventory policy each averaged +3.02 to +3.03 target-averaged chips. The pilot did not establish an improvement from training.

The opponent adapter matched the per-asset features, legal masks, and first five shared features on 200 recorded decisions. The last market event age can differ when prior events are unavailable in the observation.

For longer runs, use `--save-every` to set the checkpoint interval. To continue, pass `--resume` with the checkpoint path, `--checkpoint` with the output path, and `--updates` with the desired total PPO update count. Resume restores the learner, optimizer, training counters, and previous training settings unless overridden. It starts fresh sandbox rounds. Use `--opponent-url` on the trainer and evaluator if the shared service uses a different address.

## Code and tests

| Location | Purpose |
| :--- | :--- |
| [figgie_bot/](figgie_bot/) | Typed state/actions, local server, and strategy worker. |
| [browser/](browser/) | Game adapter, extension relay, and execution controls. |
| [strategies/](strategies/) | Trading strategies and their configuration. |
| [strategy_rl/](strategy_rl/) | Trading sandbox, frozen opponent service, PPO training, and evaluation. |
| [tests/](tests/) | Worker/server tests and simulated browser integration tests. |
| [Protocol reference](docs/protocol.md) | Game events and order message formats. |

```bash
uv run python -m unittest discover -s tests -v
```

See [browser test instructions](tests/browser/README.md) for adapter and relay checks. These simulate the game; they do not verify live Chrome permissions or network transport.
