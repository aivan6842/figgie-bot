# Operating guide

[Project overview](../README.md) · [Local model setup](local-model.md)

A browser adapter connected to a **Python strategy running on your computer**, outside Chrome. No build step or cloud server is required. Python dependencies are managed with uv.

Your strategy implements initialization and decision methods:

```python
from figgie_bot.models.actions import Action
from figgie_bot.models.market import MarketState
from figgie_bot.models.strategy import BaseStrategy

class Strategy(BaseStrategy):
    def initialize(self, initial_state: MarketState) -> None:
        pass

    def decide(self, state: MarketState) -> list[Action]:
        # Run simulations and return trading actions.
        return []
```

The included [`strategies/observe.py`](../strategies/observe.py) returns `[]` (no action). Your threshold strategy is in `strategies/simple.py`; no simulation model is implemented.

## Project layout

```text
figgie_bot/                 Python application
  models/                    Typed immutable state/actions and JSON conversion
  server.py                  Local HTTP server and worker scheduling
  worker.py                  Strategy process and JSON transport
strategies/                 Trading strategies
  observe.py                 Default: return [], never trade
  simple.py                  Buy offers <= 3; sell bids >= 10
browser/                     Chrome extension loaded with Load unpacked
  manifest.json
  adapter.js                 Game events, market state, and order execution
  relay.js / background.js   Local server connection
tests/                      All test code (see below)
  test_server.py             Python worker/server tests
  fixtures/                  Test-only Python strategy
  browser/                   Simulated browser tests and their runners
    adapter.html             Adapter test page with a fake game socket
    relay.html               Extension relay test page with a fake server
    fixtures/                Captured buy/sell protocol examples
    run_chrome.py           Runs both test pages in Chrome
    run_jsc.py              Optional Linux runner using a simulated DOM
docs/                       Protocol reference
```

The HTML files are **test pages**, not part of the game, server, or installed extension. A browser needs a document to load the adapter and execute JavaScript assertions; these pages provide that document and simulate the external game/server. See [browser test details](../tests/browser/README.md).

## Start the Python server

With uv installed, create the project environment and start the server:

```bash
cd ~/Desktop/figgie-bot
uv sync
uv run python -m figgie_bot
```

Incoming market states are printed as full, formatted JSON in this terminal **before** computation starts, followed by the completed decision's timing/action count. This includes your hand, cash, all quotes, recent trades, and remaining time. Restart the server after pulling code changes. The extension connects automatically during an active game. If no states appear, check the panel for errors or click **Connect server**.

**Keep this terminal running while using the bot.** The server listens only at `http://127.0.0.1:8765`. It starts a separate Python strategy process on the first decision request. Ctrl+C stops the server and its active strategy process.

To use a different strategy file:

```bash
uv run python -m figgie_bot --strategy strategies/simple.py
```

uv manages dependencies in `pyproject.toml` and `uv.lock`, with the local environment in `.venv/` (ignored by Git). `.python-version` selects Python 3.14, matching the interpreter available for this setup; the project supports Python 3.10 or newer. `uv sync` creates or updates the environment, and `uv run` uses it without manual activation.

Add simulation dependencies with `uv add PACKAGE_NAME`; uv updates both project metadata and the lockfile. Commit those files, not `.venv/`. The strategy worker uses the same interpreter/environment as the server, so installed packages are available to your strategy. Pydantic handles model validation and serialization.

If you prefer an activated shell, run `source .venv/bin/activate`, then `python -m figgie_bot`.

## Load the browser adapter

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select this repository's **`browser` directory**.
3. Open or refresh <https://www.figgie.com/play/> and enter a private game with bots.
4. The bottom-right **Figgie bot · adapter** panel shows connection status and received/sent event counters. Manual trading is logged even with the strategy disconnected.
5. The extension automatically connects to the running Python server when your player enters an active round. No console command is needed. Its decision count should increase, and the terminal should print received states.

The adapter always starts with the widget's **Dry run** checkbox checked, submitting no strategy orders. Uncheck it during an active round to switch to **LIVE** execution; check it again to resume logging-only evaluation. The mode label shows which behavior is active. The default strategy returns `[]` (no action). If the server isn't running yet or loses its connection, the adapter retries every five seconds while a game is active. Successful reconnection remains in dry run. You can also click **Connect server** in the panel to retry immediately.

Strategy errors and invalid actions stop evaluation until you fix the issue and click **Connect server**. They are not automatically retried. `figgieBot.disconnectNative()` explicitly pauses both automatic requests and retries until you reconnect or reload the page.

`connectNative()` remains an optional console API for connecting to the local Python server. `nativeEnabled` means requests are enabled, not that a request has succeeded; a completed decision and an empty `warning` confirm a successful request. The current extension version is `0.6.0`.

The extension uses an isolated relay and service worker to reach localhost. Its localhost host permission is required. A standalone adapter snippet can observe events, but local strategy requests require the extension relay. See [Chrome's network-request documentation](https://developer.chrome.com/docs/extensions/develop/concepts/network-requests).

## Write your Python strategy

Edit [`strategies/simple.py`](../strategies/simple.py), then run it with `uv run python -m figgie_bot --strategy strategies/simple.py`. Define a `Strategy(BaseStrategy)` class with a no-argument constructor and implementations of both `initialize(self, initial_state)` and `decide(self, state)`. Use `pass` in `initialize` if no setup is needed. `decide` receives a real immutable `MarketState` instance, not a dictionary. Import types from their modules: [`models.actions`](../figgie_bot/models/actions.py) for actions, [`models.market`](../figgie_bot/models/market.py) for market state, [`models.common`](../figgie_bot/models/common.py) for enums and suit maps, and [`models.strategy`](../figgie_bot/models/strategy.py) for the base strategy:

- `state.self`: `PlayerState` with `seat_id`, `cash`, and a `SuitMap[int]` hand.
- `state.quotes`: `SuitMap[Market]`, each containing `bid: Quote | None`, `offer: Quote | None`, and `last_price: int | None`.
- `state.recent_trades`: a tuple of up to 30 `Trade` objects, newest first.
- `state.time_remaining_seconds`: `float | None`.

For example, use `state.self.hand.hearts` or `state.self.hand[Suit.HEARTS]`, and check `state.quotes.hearts.offer is not None` before accessing its price. Frozen Pydantic models, immutable suit maps, and tuples prevent accidental state mutation. Python field names use snake_case; the worker converts the browser's camelCase JSON at the boundary.

Return a list of typed actions; use `[]` to do nothing:

```python
from figgie_bot.models.actions import Action, QuoteAction, CancelAction, TakeAction
from figgie_bot.models.common import Side, Suit
from figgie_bot.models.market import MarketState
from figgie_bot.models.strategy import BaseStrategy

class Strategy(BaseStrategy):
    def __init__(self):
        self.decisions = 0

    def initialize(self, initial_state: MarketState) -> None:
        # Compute priors from the first observed state of this game.
        self.initial_hand = initial_state.self.hand

    def decide(self, state: MarketState) -> list[Action]:
        self.decisions += 1
        # Store game-specific history and caches on self.
        return []

# Action shapes (examples, not strategy recommendations):
QuoteAction(suit=Suit.HEARTS, side=Side.BID, price=8)     # Post a bid
CancelAction(suit=Suit.HEARTS, side=Side.OFFER)          # Cancel your offer
TakeAction(suit=Suit.HEARTS, side=Side.OFFER, price=8)   # Buy the existing offer
TakeAction(suit=Suit.HEARTS, side=Side.BID, price=8)     # Sell into the existing bid
```

Construct models with keyword arguments, as shown above.

`Action` is the union `QuoteAction | CancelAction | TakeAction`. Prices are required for quotes and acceptances, and absent from cancellations. Enum values prevent string typos in typed strategy code. The worker also validates input values and the entire returned list at runtime: invalid prices, enum values, dictionary actions, `None`, and non-list returns are rejected. No coercion from strings to prices is performed. Your editor/type checker can check the annotated API; Python itself enforces the value constraints at these boundaries.

Return `[]` to do nothing, `[action]` for one order, or several actions in priority order. Lists are limited to 64 actions; execution is paced at one submission per 100ms. Prices must be integer chips from 1 to 99. `decide` must be a regular synchronous method, not an `async def` coroutine. Match lifecycle, socket messages, and quote IDs remain outside the strategy.

Strategies must use typed state attribute access and return `list[Action]`, not dictionaries, a bare action, or `None`. The worker serializes the list to the browser's `actions` array.

Lists express ordered intentions, not an atomic transaction. After each 100ms wait the adapter rechecks the decision's version, market revision, round, arming state, and age. A newer market update, disarm, or expiry drops the unsent remainder. Each acceptance also checks the original quote ID. Within a batch, already submitted acceptances reserve cash/cards and a quote cannot be accepted twice; no credit is assumed from pending fills. `batchDiscarded` and `actionSkipped` records explain omissions.

For this update, restart the server **and reload the extension/game tab** to use version `0.6.0` with paced multi-action execution. Save any recording before refreshing.

Ordinary `print()` calls from your strategy and import-time code are redirected to the server terminal, preserving the worker's JSON transport. Exceptions print a traceback there and disarm browser execution. `computeMs` measures instance restoration, `decide`, action validation, and checkpoint serialization, excluding interpreter startup/imports; `roundTripMs` also includes startup, imports, transport, and bridge overhead.

The worker imports your strategy once per process. On the first state of a new match, round, or browser client, it constructs `Strategy()` and calls the required synchronous `initialize(initial_state)` hook. The hook returns `None`; store computed priors and caches on `self`. Initialization receives the first observed state, which may be mid-game if you connect late. New market updates cannot cancel or restart initialization. Only after the initialized instance is checkpointed do decisions begin, using the latest available snapshot. Cancelling or failing a decision preserves that initialized baseline, so initialization does not repeat.

While initialization runs, the server returns `initializing: true`; the widget shows “Initializing strategy…” and polls once per second until ready. Market updates also send fresh requests without restarting initialization. A new game replaces obsolete initialization, and server shutdown stops it. Initialization errors fault evaluation; reconnecting retries setup. The separate `--init-timeout` defaults to 60 seconds and includes imports, construction, the hook, and checkpoint serialization:

```bash
uv run python -m figgie_bot --init-timeout 120 --timeout 5
```

Initialization runs in a dedicated process that can be reused for the first decision once setup completes. Each decision runs with a private copy of the last committed strategy instance. The server commits the updated instance only after it receives and validates a complete result that has not been superseded. Completed decisions returning `[]` also commit state. Pausing or reconnecting within the same game does not itself reset committed state. Reload the extension and game tab after this update so the browser sends match and round identifiers.

## New states cancel old computations

When a newer state arrives during a calculation, the server kills the old worker and immediately starts a worker for the latest state, restored from the last committed checkpoint. All instance changes from cancelled, failed, invalid, or timed-out decisions are discarded. Request versions reject older requests arriving late. A new match, round, or browser client starts with a fresh instance; restarting the server clears checkpoints.

Checkpoints use Python pickle, so instance attributes must be picklable (ordinary lists, dictionaries, and model instances work; open sockets, locks, and local functions do not). Serialization failure rejects the entire decision and preserves the previous checkpoint. Keep game-specific mutable state on `self`: module globals, class attributes, external files, and other side effects are outside this transaction. Strategy prints remain visible even if a decision is later cancelled. The private worker response, including its encoded checkpoint, is limited to 16 MiB.

The commit boundary is server acceptance of the current, validated decision, including its checkpoint; it does not wait for browser execution or trade fills. Browser age, execution, and quote checks still apply independently. `computeMs` includes state restoration and checkpoint serialization. Worker startup/imports repeat after cancellation; include that overhead when measuring end-to-end latency. Do not launch independent simulation subprocesses from your strategy yet: cancellation manages the strategy worker, not an arbitrary descendant process tree.

Quote updates, trades, and quote removals/cancellations trigger strategy requests. Synchronous market-event bursts are combined into one latest-state request. Timer ticks and profile updates do not start or interrupt computations. Time remaining is still included, using the latest value, when a market update is sent. Initial connection, round start/resume, and reconnection can also seed a decision. During busy markets, slow decisions may be repeatedly cancelled, so measure how many decisions remain useful. Responses older than 1,000ms are discarded by default:

```js
figgieBot.config.maxDecisionAgeMs = 1000
```

The decision timeout covers worker startup/imports (after cancellation), input delivery, restoration, and computation; its default is 10 seconds:

```bash
uv run python -m figgie_bot --timeout 5
```

Keep the decision timeout below the extension's 12-second timeout (the page timeout is 15 seconds). A timeout terminates the worker and reports an error. One server manages one active computation globally; use one trading tab, since another tab's newer request also supersedes existing work.

## Inspect and control the bot

```js
figgieBot.marketState()        // Exact decision input; null until your player is present
figgieBot.snapshot()           // Adapter diagnostics, including round/lifecycle metadata
figgieBot.status()             // Local status, errors, compute and round-trip timings
figgieBot.config.console = true // Log retained events to DevTools
await figgieBot.decideNow()    // New local decision; supersedes existing work
figgieBot.records()            // Detached retained records
figgieBot.download()           // Save recording as JSON
figgieBot.disarm()             // Continue computing, disable trading
figgieBot.disconnectNative()   // Stop sending states; ignore outstanding responses
figgieBot.stop()               // Remove adapter listeners/panel; leave game socket intact
```

Disconnecting the browser adapter does not stop a calculation already running on the server; it will finish, be superseded, time out, or stop when you stop the server. Returned actions cannot execute after disconnect.

Use the widget's **Dry run** checkbox to control order execution:

- **Checked:** compute and log strategy actions, without submitting them to Figgie.
- **Unchecked:** live mode; submit valid strategy actions to Figgie.

Unchecking requests a fresh decision so a result computed in dry run is never executed later as live. Checking immediately disarms execution and invalidates in-flight results and unsent batch actions; calculations and logs continue. Already submitted quotes remain on the market until filled or cancelled.

Live mode is available only with the local connection enabled and an active player round. The checkbox automatically returns to checked when execution is disarmed by a round change, pause, disconnect, reconnect, or strategy/transport error. Live mode is not persisted across page reloads. No console command is needed.

The equivalent optional console APIs remain `figgieBot.arm()` and `figgieBot.disarm()`; `figgieBot.status().dryRun` reports the current mode.

Connection failures, pauses, round changes, and disconnects disarm execution. Connection failures retry automatically in dry run. For strategy errors, fix the code, restart the server, then click **Connect server**. This also reconnects in dry run. Arming requires an active player round; a decision started before arming cannot later execute as an armed decision.

## After editing your Python strategy

No compilation is needed. If execution is live, check **Dry run** in the widget before editing.

1. Stop the server terminal with **Ctrl+C**.
2. Edit your strategy and restart:

   ```bash
   uv run python -m figgie_bot
   ```

   For your first strategy, use `uv run python -m figgie_bot --strategy strategies/simple.py`. Restart with the same command after each edit. Without `--strategy`, the server loads `strategies/observe.py` and never trades.

3. The extension automatically retries a lost server connection. If evaluation stopped on a strategy error, click **Connect server** after fixing it. Inspect dry-run decisions before explicitly arming again.

There is no automatic file watcher. Restarting ensures Python imports the updated strategy and supporting modules. **Strategy-only edits require no extension reload or game refresh.**

## Reload after adapter changes

1. Download recordings you want to keep; refreshing clears the in-memory log.
2. Open `chrome://extensions` and **Reload** Figgie Bot Adapter. It must point at this repository's `browser` directory. Accept the localhost permission if Chrome requests it.
3. Refresh the game tab.
4. Start or enter a game with the Python server running. The extension connects automatically.

For optional console checks, `figgieBot.version` should be `"0.6.0"`, and `figgieBot.marketState()` (capital S) shows the current strategy input.

If those methods are missing, an older adapter is loaded or DevTools is in the wrong context. Remove older manually run adapter snippets. An unavailable player state returns `null`. Strategies run through the local server connection.

## Recordings and tests

Start the local Python server and check **Record game to disk** in the adapter before joining or starting a game. This works with **Dry run** checked. The server writes one JSON Lines file per round under the repository's gitignored `data/` directory. Names use UTC date and time to the second, for example `2026-12-13T21-52-00Z.jsonl`, with a numeric suffix if that name is taken. The first line contains file metadata, including the match ID and round number. Each subsequent line is an event with its match ID, round and adapter instance ID.

For unattended collection, enable **Auto-restart fresh games** alongside **Record game to disk** in dry run. Keep the results dialog open. The adapter waits for the completed round to save, uses **End Game**, opens **Create New**, clicks **Create Game** on the **Standard** card, disables human joins, selects **Hard**, adds three bots, and starts with **Are you ready?**. It checks that the new match begins in round 1 with three bots and 350 chips per seat. The checkbox resets on reload and switches off if a transition fails.

Disk recordings contain incoming quotes, cancellations, and fills with `actorIsBot: true`, plus the final reveal. For a fill, the actor is the taker. The adapter matches the fill's quote ID against quotes from the same round, including human quotes. It checks the suit, price, and quote owner. Unattributed actions stay out of the file. A file opens on the first recorded bot action or reveal in a round. Start recording before the deal to capture opening quotes.

Bot actions retain their browser receive time and monotonic elapsed milliseconds. Fill rows also carry maker and taker seats and the server countdown when the latest trade-history row matches. Sequence numbers can have gaps because they reflect the order of events received by the adapter.

The final match-state event retains the sanitized trade history, including human fills and the hand snapshots Figgie reveals. The round-end event also saves the starting and final hands available in Figgie’s player store after settlement, including rounds without trades. Timer ticks and standalone human action rows stay in the browser diagnostic log. When the bridge is unavailable, keep the tab open while queued actions retry and wait for the saved status before closing or refreshing it. The checkbox resets on reload.

Click **Download recording** or use `figgieBot.download()`. Events are retained in tab memory, with the newest 5,000 records kept. Refreshing/closing loses them. Clearing the log clears retained records; counters remain totals since injection.

- `in`: game server events.
- `out`: game-client requests, including manual actions and housekeeping.
- `local`: decision inputs/outputs, timings, superseded work, and errors.

A sent request is not a confirmed fill. Common credential fields are omitted, but recordings still contain game data; keep them private.

Python tests need no compiler or socket access:

```bash
uv run python -m unittest discover -s tests -v
```

They exercise real worker processes: state/action translation, Python prints, exceptions, cancellation, version ordering, timeouts, and the existing HTTP handler contract.

Browser tests simulate the game and local relay, including four captured manual buy/sell executions. With installed Chrome/Chromium, run `uv run python tests/browser/run_chrome.py` to execute both HTML test pages. On Linux with `libjavascriptcoregtk-4.1.so.0`, run without Chrome or a local HTTP server:

```bash
uv run python tests/browser/run_jsc.py
uv run python tests/browser/run_jsc.py tests/browser/relay.html
```

Mocks do not verify actual Chrome permissions or network transport. The game integration derives from the supplied Figgie bundle, whose module IDs can change. See [the protocol guide](protocol.md).

## Model-driven strategy

Set `OPENAI_API_KEY` in your server environment, then run:

```bash
uv run python -m figgie_bot --model YOUR_MODEL_ID
```

This selects the agentic strategy: one structured model decision per snapshot,
with Figgie rules, public market data, quotes, and your hand/cash in the prompt.
See [strategy setup and latency notes](../strategies/README.md#model-driven-strategy)
for dry-run setup, model requirements, API costs, and decision expiry settings.

