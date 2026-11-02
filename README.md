# Figgie bot

A browser adapter connected to a **Python strategy running on your computer**, outside Chrome. No build step, third-party Python packages, or cloud server is required.

Your strategy has one entry point:

```python
def decide(state: dict) -> list[dict]:
    # Run simulations and return trading actions.
    return []
```

The included [`figgie_bot/strategy.py`](figgie_bot/strategy.py) returns no actions. No trading strategy or simulation model has been implemented for you.

## Project layout

```text
figgie_bot/                 Python application
  strategy.py                Your simulation and decide(state) function
  server.py                  Local HTTP server and worker cancellation
  worker.py                  Strategy process and JSON transport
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

The HTML files are **test pages**, not part of the game, server, or installed extension. A browser needs a document to load the adapter and execute JavaScript assertions; these pages provide that document and simulate the external game/server. See [browser test details](tests/browser/README.md).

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
uv run python -m figgie_bot --strategy path/to/your/strategy.py
```

uv manages dependencies in `pyproject.toml` and `uv.lock`, with the local environment in `.venv/` (ignored by Git). `.python-version` selects Python 3.14, matching the interpreter available for this setup; the project supports Python 3.10 or newer. `uv sync` creates or updates the environment, and `uv run` uses it without manual activation.

Add simulation dependencies with `uv add PACKAGE_NAME`; uv updates both project metadata and the lockfile. Commit those files, not `.venv/`. The strategy worker uses the same interpreter/environment as the server, so installed packages are available to your strategy. There are no third-party dependencies by default.

If you prefer an activated shell, run `source .venv/bin/activate`, then `python -m figgie_bot`.

## Load the browser adapter

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select this repository's **`browser` directory**.
3. Open or refresh <https://www.figgie.com/play/> and enter a private game with bots.
4. The bottom-right **Figgie bot · adapter** panel shows connection status and received/sent event counters. Manual trading is logged even with the strategy disconnected.
5. The extension automatically connects to the running Python server when your player enters an active round. No console command is needed. Its decision count should increase, and the terminal should print received states.

The adapter always starts in **dry run**, submitting no orders. The default strategy returns an empty action list. If the server isn't running yet or loses its connection, the adapter retries every five seconds while a game is active. Successful reconnection remains in dry run. You can also click **Connect server** in the panel to retry immediately.

Strategy errors and invalid actions stop evaluation until you fix the issue and click **Connect server**. They are not automatically retried. `figgieBot.disconnectNative()` explicitly pauses both automatic requests and retries until you reconnect or reload the page.

`connectNative()` remains an optional console API for connecting to the local Python server. `nativeEnabled` means requests are enabled, not that a request has succeeded; a completed decision and an empty `warning` confirm a successful request. The current extension version is `0.4.1`.

The extension uses an isolated relay and service worker to reach localhost. Its localhost host permission is required. A standalone adapter snippet can observe events, but local strategy requests require the extension relay. See [Chrome's network-request documentation](https://developer.chrome.com/docs/extensions/develop/concepts/network-requests).

## Write your Python strategy

Edit [`figgie_bot/strategy.py`](figgie_bot/strategy.py). Your `decide(state)` function receives:

- `state['self']`: your seat ID, cash, and hand counts for all four suits.
- `state['quotes']`: each suit's bid, offer, and last traded price.
- `state['recentTrades']`: up to 30 public trades, newest first.
- `state['timeRemainingSeconds']`: remaining round time, or `None` when unavailable.

Unavailable quotes/prices are `None`. Match lifecycle, socket messages, and quote IDs stay in the adapter. Return a list of actions:

```python
# Post a bid:
{"kind": "quote", "suit": "hearts", "side": "bid", "price": 8}

# Cancel your offer:
{"kind": "cancel", "suit": "hearts", "side": "offer"}

# Buy an existing offer at the price in the input state:
{"kind": "take", "suit": "hearts", "side": "offer", "price": 8}

# Sell into an existing bid:
{"kind": "take", "suit": "hearts", "side": "bid", "price": 8}
```

These are action shapes, not a recommended strategy. Return `[]` to do nothing. Start with at most one action per decision; the adapter has a 100ms submission rate limit. Prices must be integer chips from 1 to 99. `decide` must be a regular synchronous function, not an `async def` coroutine.

Ordinary `print()` calls from your strategy and import-time code are redirected to the server terminal, preserving the worker's JSON transport. Exceptions print a traceback there and disarm browser execution. `computeMs` measures `decide`, excluding interpreter startup/imports; `roundTripMs` also includes startup, imports, transport, and bridge overhead.

The worker imports your strategy once and reuses it for completed consecutive requests. Keep decisions based on the supplied state; Python globals and imported modules may be lost when computation is cancelled.

## New states cancel old computations

When a newer state arrives during a calculation, the server **kills the old strategy process and starts a new process for the latest state**. It does not wait for the old simulation to finish. Request versions reject older requests arriving late, and the browser ignores obsolete responses.

This keeps the simple `decide(state)` interface and forcibly interrupts CPU-bound Python. It also **resets globals, caches, random generator state, and imported modules**. Python interpreter startup and imports repeat after cancellation; include that overhead when measuring end-to-end decision latency. The server remains running throughout. Do not launch independent simulation subprocesses from your strategy yet: cancellation manages the strategy worker, not an arbitrary descendant process tree.

Quote updates, trades, and quote removals/cancellations trigger strategy requests. Synchronous market-event bursts are combined into one latest-state request. Timer ticks and profile updates do not start or interrupt computations. Time remaining is still included, using the latest value, when a market update is sent. Initial connection, round start/resume, and reconnection can also seed a decision. During busy markets, long simulations may be repeatedly interrupted, so measure how many decisions actually finish. Responses older than 1,000ms are discarded by default:

```js
figgieBot.config.maxDecisionAgeMs = 1000
```

The server's hard timeout covers strategy startup/imports, input delivery, and computation; its default is 10 seconds:

```bash
uv run python -m figgie_bot --timeout 5
```

Keep this below the extension's 12-second timeout (the page timeout is 15 seconds). A timeout terminates the worker and reports an error. One server manages one active computation globally; use one trading tab, since another tab's newer request also cancels existing work.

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

When ready to allow orders in your private game:

```js
figgieBot.arm()
```

Connection failures, pauses, round changes, and disconnects disarm execution. Connection failures retry automatically in dry run. For strategy errors, fix the code, restart the server, then click **Connect server**. This also reconnects in dry run. Arming requires an active player round; a decision started before arming cannot later execute as an armed decision.

## After editing your Python strategy

No compilation is needed. If you have armed order execution, call `figgieBot.disarm()` before editing.

1. Stop the server terminal with **Ctrl+C**.
2. Edit your strategy and restart:

   ```bash
   uv run python -m figgie_bot
   ```

   Include `--strategy path/to/your/strategy.py` if using a different file.

3. The extension automatically retries a lost server connection. If evaluation stopped on a strategy error, click **Connect server** after fixing it. Inspect dry-run decisions before explicitly arming again.

There is no automatic file watcher. Restarting ensures Python imports the updated strategy and supporting modules. **Strategy-only edits require no extension reload or game refresh.**

## Reload after adapter changes

1. Download recordings you want to keep; refreshing clears the in-memory log.
2. Open `chrome://extensions` and **Reload** Figgie Bot Adapter. It must point at this repository's `browser` directory. Accept the localhost permission if Chrome requests it.
3. Refresh the game tab.
4. Start or enter a game with the Python server running. The extension connects automatically.

For optional console checks, `figgieBot.version` should be `"0.4.1"`, and `figgieBot.marketState()` (capital S) shows the current strategy input.

If those methods are missing, an older adapter is loaded or DevTools is in the wrong context. Remove older manually run adapter snippets. An unavailable player state returns `null`. Strategies run through the local server connection.

## Recordings and tests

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

Mocks do not verify actual Chrome permissions or network transport. The game integration derives from the supplied Figgie bundle, whose module IDs can change. See [the protocol guide](docs/protocol.md).
