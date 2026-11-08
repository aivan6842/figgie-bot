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
