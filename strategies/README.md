# Strategies

- `observe.py`: default observation-only strategy; always returns `[]`.
- `simple.py`: your threshold strategy: sell into bids >= 10 and buy offers <= 3. It skips own quotes/missing quotes, requires cards to sell, and limits planned purchases to existing cash.

Implement `decide(state: MarketState) -> list[Action]` using the types in `figgie_bot.models`. Return a list of `QuoteAction`, `CancelAction`, or `TakeAction` objects in priority order; use `[]` to do nothing. Lists are paced and revalidated by the adapter, and unsent actions are dropped when the market changes. They are not atomic. Strategy files can import shared helpers from this package.

From the repository root, start your strategy with:

```bash
uv run python -m figgie_bot --strategy strategies/simple.py
```

After editing: check **Dry run** in the widget if execution is live, stop the server with Ctrl+C, then run the same command again. No compilation or extension reload is needed for strategy-only edits. Reload the extension and game once for this multi-action API update (version 0.6.0). Connection failures retry automatically; after a strategy error, click **Connect server** in the panel once the server is restarted. Evaluation starts/resumes in dry run; uncheck **Dry run** only when you want strategy orders submitted.
