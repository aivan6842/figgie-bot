# Strategies

- `observe.py`: default observation-only strategy; always returns `[]`.
- `simple.py`: your threshold strategy: sell into bids >= 10 and buy offers <= 3. It skips own quotes/missing quotes, requires cards to sell, and limits planned purchases to existing cash.

The sandbox evaluator uses [inventory_policy.py](inventory_policy.py) for the public-inventory baseline and [profit_policy.py](profit_policy.py) for the learned correction. Both consume sandbox observations. Their training commands and checkpoints are documented in the [research workspace](../imitation_learning/README.md).

Define a `Strategy(BaseStrategy)` class (import `BaseStrategy` from `figgie_bot.models.strategy`) with a no-argument constructor and implement `decide(self, state: MarketState) -> list[Action]` using types from `figgie_bot.models.actions`, `figgie_bot.models.market`, and `figgie_bot.models.common`. Return a list of `QuoteAction`, `CancelAction`, or `TakeAction` objects in priority order; use `[]` to do nothing. Lists are paced and revalidated by the adapter, and unsent actions are dropped when the market changes. They are not atomic. Strategy files can import shared helpers from this package.

Implement `initialize(self, initial_state: MarketState) -> None` for game-specific priors, or use `pass` if no setup is needed. Both `initialize` and `decide` are abstract methods and must be implemented. It runs after construction, on the first observed state, before any decisions. Market updates cannot cancel setup; after it finishes, decisions use the initialized checkpoint and the latest snapshot. The browser polls while initialization is in progress, including in quiet markets. `--init-timeout` controls setup separately (60 seconds by default). New games and server shutdown can stop obsolete setup; errors/timeouts require reconnecting to retry.

Store history and caches on `self`. Decisions restore the last committed instance; the server commits a new checkpoint only after a complete, validated result is still current. New market updates immediately kill obsolete computation, discarding its instance changes. Errors, invalid actions, serialization failures, and timeouts also preserve the previous checkpoint. New matches/rounds/clients and server restarts start fresh. Instance attributes must be picklable; globals and external side effects are not checkpointed. Commit means server acceptance, not browser execution or trade fills. Reload the extension and game tab after migrating to this API so game identifiers are sent.

From the repository root, start your strategy with:

```bash
uv run python -m figgie_bot --strategy strategies/simple.py
```

After editing: check **Dry run** in the widget if execution is live, stop the server with Ctrl+C, then run the same command again. No compilation or extension reload is needed for strategy-only edits. Reload the extension and game once for this multi-action API update (version 0.6.0). Connection failures retry automatically; after a strategy error, click **Connect server** in the panel once the server is restarted. Evaluation starts/resumes in dry run; uncheck **Dry run** only when you want strategy orders submitted.

### Quote-capable PPO

First [train a new checkpoint](../imitation_learning/README.md#ppo-with-passive-quotes) with the corrected rules. Run the trained maker checkpoint through the Chrome extension using the local strategy server. The frozen opponent service is only needed for sandbox rollouts.

```bash
FIGGIE_PPO_CHECKPOINT=imitation_learning/artifacts/strategy_rl/maker-ppo-figgie.pt \
  uv run python -m figgie_bot --strategy strategies/maker_ppo.py --device cuda
```

Select the checkpoint explicitly with `FIGGIE_PPO_CHECKPOINT`. The default is `imitation_learning/artifacts/strategy_rl/maker-ppo-figgie.pt`. The example uses the GPU for inference. Omit `--device cuda` to use the CPU default. Both modes choose the highest-scoring legal action. Join a private four-player game with three bots and check the proposed actions in **Dry run**. If needed, click **Connect server**. Uncheck **Dry run** to submit orders during the active round.

The strategy consumes live snapshots and observed transfers. It pauses for the round if the trade history has a gap or a fill is missing counterparties. The checkpoint was trained with sandbox observations, payout rules, and frozen opponents. Live timing and opponent behavior differ, so sandbox profit is only evidence for sandbox performance.

### Bayesian strategy

`bayesian_strat.py` implements 12 configuration posteriors, stratified sampled
opponent hands, trade-history likelihood updates, and one executable action per
snapshot based on marginal terminal payout (including ties and the bonus).
Defaults: 1,000 samples per configuration, 2-chip minimum expected profit,
25% price-model noise, and an 8-chip price scale. Constructor parameters allow
experiments; the server uses defaults. `diagnostics` records probabilities, ESS,
quote valuations, and any reason for stopping decisions.

Reload the adapter and start at a fresh deal. It now supplies `playerSeats` and
`tradeCount` (the full store trade-history length). Trades remain newest first.
The strategy uses the count plus overlapping history to distinguish identical
trades from repeated snapshots. Missing history, unknown counterparties, roster
changes, mid-round starts, or inconsistent own holdings stop decisions for the
round. A new strategy lifecycle at the next deal resets inference. This relies on
the store retaining its full round history; pruning is not supported.

Passive quotes do not change beliefs. Completed trade prices use a discrete
Laplace-shaped likelihood centered on an opponent's initial-hand expected
per-card payout, mixed with uniform price noise. With unknown aggressor, the
model mixes the two opponents' price distributions; it excludes my own beliefs
as independent evidence. This is a conditional price model given the trading
pair and suit, not a calibrated model of order arrival or quote acceptance.
It currently omits opponents' bonus valuations and their learning from public
history. Those are limitations to evaluate with recorded rounds, not claims of
optimal behavior. Seller ownership is enforced on actual trades and conditioned
on locally when valuing a potential purchase.

Low effective sample size triggers fresh initial-deal proposals and a full
history importance-weighting replay. This restores possible lost configurations
without assigning arbitrary posterior weights. If proposals cannot explain the
history, decisions stop. Longer or highly informative histories may require a
more efficient conditional proposal or MCMC rejuvenation implementation.

No future-trading rollout or empirical parameter calibration is included. Use
existing dry-run mode to collect evaluation data before judging performance.

### Model-driven strategy

`agentic.py` uses one model call per market snapshot. For OpenAI Responses, set
`OPENAI_API_KEY` in the server environment and choose a model supporting
Structured Outputs:

```bash
uv run python -m figgie_bot --model YOUR_MODEL_ID
```

`--model` selects `strategies/agentic.py`; explicitly specifying that strategy
also works. Other strategies keep their existing behavior and do not accept
`--model`. No extra Python dependencies are required.

For a running local llama.cpp server, use its model alias and API base URL:

```bash
uv run python -m figgie_bot --model figgie-qwen --base-url http://127.0.0.1:8080/v1
```

This selects local chat completions without requiring or sending an OpenAI API
key. It uses the same rules, initial/current observations, output schema, and
action validation. Requests enable `cache_prompt`, disable thinking, and cap
output at 256 tokens; truncated responses are rejected. Stable messages precede
the current snapshot. The persistent llama.cpp process owns the loaded model
and prompt cache independently of cancellable strategy workers. No OpenAI cache
parameters are sent; llama.cpp usage/timing logs report reuse when available.
See the [local setup and dry-run instructions](../docs/local-model.md).

The system prompt contains Figgie rules, settlement, action semantics and the
objective. Each request includes the initial observation and the current public
state, then quotes, then your hand/cash. Only observed information is sent.
The model returns zero or one typed action. Invalid output, refusal and API
errors fault the strategy through the existing server error path; infeasible
actions become a no-op. No retries or separate tool/planning loop are used.
There is no conversation memory beyond the initial observation and the latest
snapshot's recent-trade window. Rules: https://www.figgie.com/how-to-play.

Start in **Dry run**. In the game page console, allow a larger decision age if
needed, for example `figgieBot.config.maxDecisionAgeMs = 10000`. The default is
only 1000ms. Server timeout remains 10 seconds; HTTP calls time out after 9
seconds. Market updates still cancel obsolete decisions regardless of age.
A busy market may prevent slow models from ever returning a usable decision.
Cancellation stops the local worker; a submitted remote request may still run
and incur charges. Dry run also makes paid API calls and sends the observations
to OpenAI (`store: false`). No live API test is part of the automated tests.

Prompt caching is enabled automatically on supported OpenAI models. Requests
use a stable `prompt_cache_key` derived from the rules and output schema, with
unchanged instructions/schema first, an immutable initial-observation message
next, and the live market/quotes/hand/cash message last. Nested JSON keys are
canonicalized; trade arrays preserve their newest-first order. No timestamps,
request IDs, or changing market data are inserted into the reusable prefix.
For GPT-5.6 and later GPT model IDs, an explicit breakpoint after the initial
observation caches the round prefix with a 30-minute TTL, without writing each
live snapshot to the cache. Earlier models and unrecognized aliases use their
automatic caching and default retention policy for compatibility.

Completed HTTP responses log `input_tokens`, `cached_tokens`, and
`cache_write_tokens` (when available) to the server terminal. `store: false`
does not disable prompt caching. Cache hits are not guaranteed: minimum prefix
length, model support, expiry and routing still apply. GPT-5.6+ requires at
least 1,024 visible prefix tokens; earlier models' thresholds depend on request
settings. I do not add padding or historical snapshots solely to meet a
threshold. Verify actual reuse using `cached_tokens` over successive decisions.
See https://developers.openai.com/api/docs/guides/prompt-caching.
