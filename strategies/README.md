# Strategies

- `observe.py`: default observation-only strategy; always returns `[]`.
- `simple.py`: your threshold strategy: sell into bids >= 10 and buy offers <= 3. It skips own quotes/missing quotes, requires cards to sell, and limits planned purchases to existing cash.

Define a `Strategy(BaseStrategy)` class (import `BaseStrategy` from `figgie_bot.models.strategy`) with a no-argument constructor and implement `decide(self, state: MarketState) -> list[Action]` using types from `figgie_bot.models.actions`, `figgie_bot.models.market`, and `figgie_bot.models.common`. Return a list of `QuoteAction`, `CancelAction`, or `TakeAction` objects in priority order; use `[]` to do nothing. Lists are paced and revalidated by the adapter, and unsent actions are dropped when the market changes. They are not atomic. Strategy files can import shared helpers from this package.

Implement `initialize(self, initial_state: MarketState) -> None` for game-specific priors, or use `pass` if no setup is needed. Both `initialize` and `decide` are abstract methods and must be implemented. It runs after construction, on the first observed state, before any decisions. Market updates cannot cancel setup; after it finishes, decisions use the initialized checkpoint and the latest snapshot. The browser polls while initialization is in progress, including in quiet markets. `--init-timeout` controls setup separately (60 seconds by default). New games and server shutdown can stop obsolete setup; errors/timeouts require reconnecting to retry.

Store history and caches on `self`. Decisions restore the last committed instance; the server commits a new checkpoint only after a complete, validated result is still current. New market updates immediately kill obsolete computation, discarding its instance changes. Errors, invalid actions, serialization failures, and timeouts also preserve the previous checkpoint. New matches/rounds/clients and server restarts start fresh. Instance attributes must be picklable; globals and external side effects are not checkpointed. Commit means server acceptance, not browser execution or trade fills. Reload the extension and game tab after migrating to this API so game identifiers are sent.

From the repository root, start your strategy with:

```bash
uv run python -m figgie_bot --strategy strategies/simple.py
```

After editing: check **Dry run** in the widget if execution is live, stop the server with Ctrl+C, then run the same command again. No compilation or extension reload is needed for strategy-only edits. Reload the extension and game once for this multi-action API update (version 0.6.0). Connection failures retry automatically; after a strategy error, click **Connect server** in the panel once the server is restarted. Evaluation starts/resumes in dry run; uncheck **Dry run** only when you want strategy orders submitted.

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
model mixes the two opponents' price distributions; it excludes our own beliefs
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
