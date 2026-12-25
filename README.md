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

The research workspace contains data preparation, imitation experiments, the frozen-opponent server, and strategy training. Checkpoints, plots, and experiment results live alongside it. See the [training and evaluation guide](imitation_learning/README.md).

## Code and tests

| Location | Purpose |
| :--- | :--- |
| [figgie_bot/](figgie_bot/) | Typed state/actions, local server, and strategy worker. |
| [browser/](browser/) | Game adapter, extension relay, and execution controls. |
| [strategies/](strategies/) | Trading strategies and their configuration. |
| [imitation_learning/](imitation_learning/) | Data preparation, experiments, trading sandbox, training, and artifacts. |
| [tests/](tests/) | Worker/server tests and simulated browser integration tests. |
| [Protocol reference](docs/protocol.md) | Game events and order message formats. |

```bash
uv run python -m unittest discover -s tests -v
```

See [browser test instructions](tests/browser/README.md) for adapter and relay checks. These simulate the game; they do not verify live Chrome permissions or network transport.
