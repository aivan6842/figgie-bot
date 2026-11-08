# Browser protocol and engine boundary

## Attachment

For the inspected bundle:

- `globalThis.__r(1303).connectSocket.getSocket()` returns the current Socket.IO client.
- `globalThis.__r(1261).getGameStore()` returns the game's observable store.
- Module `1334` contains the event constants.

The adapter polls once per second for socket replacement. It never creates a second socket, logs in, or calls reconnect itself. Listeners use `onAny`, `onAnyOutgoing` (if supported), and explicit connection lifecycle callbacks. Stop removes only those callbacks, not the game's listeners. `MAIN` world extension execution is required to access the page's Metro globals.

If the panel reports a lookup failure, inspect the current game bundle for `connectSocket`, `getSocket`, and `getGameStore`. Update `socketModuleId` / `storeModuleId` at the top of `browser/adapter.js`, then reload. For console experiments, change `figgieBot.config.socketModuleId` or `.storeModuleId`; the next poll retries. Do not scan arbitrary module IDs: requiring modules can have side effects.

A disconnected panel differs from a connected panel with zero received events: the latter needs a game event. Try entering a match or making a quote. The adapter deliberately ignores account and achievement events. If it is connected but event names changed, update the event filter after inspecting the bundle.

## Recordings (schema version 1)

Exports contain `schemaVersion`, `adapterVersion`, `startedAt`, `exportedAt`, `dropped`, and `records`.

Each record contains:

- `seq`: increasing sequence since adapter injection.
- `at`: ISO wall-clock time.
- `elapsedMs`: monotonic milliseconds since adapter injection; not server time or network latency.
- `direction`: `in`, `out`, or `local`.
- `event`: Socket.IO event name or adapter event name.
- `payload`: detached JSON-compatible data, with common credential fields omitted.

Local `snapshot` records capture adapter state at attachment; `marketState` records capture strategy input on explicit resync/reconnect. A recording begun mid-round has no earlier event history. Raw payloads may contain encrypted fields; the adapter does not decrypt them. Collections are capped at 200 elements and depth at 12, so this is a diagnostic format, not a lossless network capture.

## Decision interface (market state schema version 1)

A `Strategy(BaseStrategy)` class implements `decide(self, state: MarketState) -> list[Action]` synchronously, using types from `figgie_bot.models.actions`, `figgie_bot.models.market`, `figgie_bot.models.common`, and `figgie_bot.models.strategy`. The Python strategy receives frozen Pydantic model instances and returns a list of `QuoteAction`, `CancelAction`, and/or `TakeAction` instances. `[]` means no action; `None`, bare actions, and dictionaries are rejected. The whole list is validated before any actions are submitted. A required synchronous `initialize(initial_state)` hook runs once per game before decisions; no `reset` or `onEvent` callback is required. The default observation strategy is `strategies/observe.py` (the threshold strategy is `strategies/simple.py`), loaded by `figgie_bot/worker.py` in a separate process.

The JSON below is the **transport format**, not the Python strategy object. The worker converts it to typed models, mapping camelCase names to snake_case fields.

```js
{
  schemaVersion: 1,
  self: {
    seatId: 0, cash: 350,
    hand: { spades: 4, clubs: 3, diamonds: 1, hearts: 2 }
  },
  quotes: {
    spades: { bid: null, offer: null, lastPrice: null },
    clubs: { bid: null, offer: null, lastPrice: null },
    diamonds: { bid: null, offer: null, lastPrice: null },
    hearts: {
      bid: null,
      offer: { seatId: 2, price: 8 },
      lastPrice: 7
    }
  },
  recentTrades: [
    { suit: "hearts", price: 7, buyer: 0, seller: 2, timeRemainingSeconds: 105 }
  ],
  timeRemainingSeconds: 100
}
```

- Hand counts include all four suits. Unavailable quotes/prices and unknown time values are `null`.
- Recent trades are newest first, limited to the latest 30 from the game's current history. They are not incremental events; repeated calls can include the same trades. Each trade's time is the game's remaining-round time, not wall-clock time.
- Inputs are detached from the game store. They contain no match IDs, lifecycle flags, socket metadata, raw payloads, deck, or opponents' hands. The engine may simply ignore time if the strategy does not use it.
- Start with a function that computes from the supplied state. If you later retain internal strategy state, lifecycle resets need an explicit design; this interface currently assumes no such persistent engine state.

### Local computation and cancellation

The adapter reads the game store after synchronous game listeners finish and combines synchronous bursts. It sends new versioned requests for quote updates, trades, and quote removals/cancellations during active trading. Timer ticks and profile updates remain in browser recordings but do not trigger decisions or cancel in-flight work. The next market request includes the latest remaining time. Connection and lifecycle transitions can seed or resume a decision. Strategy computation runs only in the local Python worker, outside the browser.

Decision triggers are intentionally limited:

| Incoming event | Adapter behavior |
| --- | --- |
| `onEventSetTradeValue` | Recompute after a bid/offer update. |
| `onEventCompleteTrade` | Recompute after a confirmed trade. |
| `onEventClearTradeValue`, `onEventCancelTrade` | Recompute after quotes are removed. |
| Round/match start, reconnect, resume, or match-state change | Update lifecycle and seed a decision only if trading is active. |
| `onRoundEnded` | Update lifecycle; do not compute once the round is ended. |
| Timer ticks and `onEventUpdatePlayerInfo` | Record for diagnostics; do not send a decision request or supersede computation. |

Explicit **Connect server**, `connectNative()`, and `decideNow()` can also request a fresh state. Automatic connection/retry can seed a request without a new market event.

Transport is `page adapter → window.postMessage → isolated relay → extension service worker → HTTP 127.0.0.1:8765 → Python server → strategy process pipes`. The extension calls only the fixed `/decide` endpoint; its host permission is for loopback. The bridge binds loopback only and requires the extension's custom header. It provides no CORS/preflight support for ordinary pages.

POST bodies contain `{clientId, version, state}`. A successful reply is `{actions, computeMs, bridgeMs}`. Superseded requests receive HTTP 409 with `{cancelled:true}`. Per-client monotonically increasing versions reject requests arriving out of order. IDs and versions remain outside the strategy state and returned actions.

Initialization is a separate phase: the first observed state constructs the strategy and invokes its required `initialize(initial_state)` hook. Market updates cannot cancel it. HTTP requests return `{initializing:true, actions:[], computeMs:0, bridgeMs:0}` while setup is pending. The adapter shows initialization status and polls via its existing one-second readiness timer, using a fresh snapshot on each request. These status replies are not decisions. Initialization checkpoints commit independently of request versions within the same game; once ready, only the latest request may start a decision. New game identity or server shutdown may cancel obsolete setup. `--init-timeout` defaults to 60 seconds independently of the decision timeout. Initialization errors are surfaced to the adapter and fault evaluation; reconnecting retries setup.

**A newer valid request kills the older worker immediately.** The latest decision restores the last committed strategy checkpoint. The server accepts a new checkpoint only after a complete result and actions have passed validation and the request is still current under the engine lock. Cancelled, failed, invalid, timed-out, or unserializable decisions cannot commit instance changes. Checkpoints are pickled strategy instances, base64-encoded only within the private worker transport; they are never returned to the browser or accepted from HTTP clients. Checkpoints and actions together are limited to 16 MiB per worker response. New match/round/client identity clears the checkpoint; server restarts also clear it. Globals and external side effects are outside this transaction. Stdio is reserved for transport; strategy prints go to stderr.

The Python worker uses JSON lines `{id, game, state, checkpoint?, phase?}` and `{id, actions, computeMs, checkpoint}`; the server validates results before sending them to the browser. It imports a file defining a `Strategy` class once per worker lifetime, creates an instance for each match/round/client, and uses the server's Python interpreter/environment. The worker parses JSON into `MarketState`, `PlayerState`, `SuitMap`, `Market`, `Quote`, and `Trade` models before calling the strategy; the typed decision is serialized back to the unchanged browser JSON format. The `actions` array contains the serialized ordered list, limited to 64 entries. An empty strategy list becomes `actions: []`. Missing quotes/times become `None`, and public trade history becomes an immutable tuple. The server uses the same model parser to reject invalid states before scheduling work. These are transport details; strategy code does not implement them. The Python setup uses Pydantic, installed by uv; no compiler is required.

The browser accepts only the latest response from the current execution epoch and game context. It rejects results if market data changed, the round is no longer active, or round-trip age exceeds `config.maxDecisionAgeMs` (default 1,000ms). It also rechecks private quote identities at execution. Timer updates neither supersede computation nor invalidate the market revision. Local `computationSuperseded` and `decisionDiscarded` records explain obsolete work. The server owns one computation globally; use one game tab.

The local connection is enabled automatically at page load and starts requesting states only in an active game. Network errors disarm execution and retry every five seconds while the game is active. A successful retry resumes dry run. Invalid actions, strategy exceptions, and server-reported worker timeouts fault evaluation without retries; fix the issue and click **Connect server** or call `figgieBot.connectNative()`. Explicit `disconnectNative()` disables both automatic requests and retries until reconnect/reload. Error messages carry a connection/strategy classification through the relay, so transport failures can be distinguished from Python failures. Worker startup/imports, input delivery, and computation have a 10-second default hard timeout; extension/page timeouts are 12/15 seconds. The worker timeout should remain below the extension timeout. Round/pause/disconnect changes invalidate in-flight results and disarm execution. A browser disconnect does not itself kill a running local calculation; stopping the bridge does.

### Debugging decisions

`figgieBot.marketState()` exposes the exact input. The extension enables dry-run evaluation automatically. `await figgieBot.connectNative()` is an optional immediate reconnect; `await figgieBot.decideNow()` explicitly sends a fresh request and supersedes previous computation. The widget's checked **Dry run** checkbox logs decisions without submitting them; unchecking arms the active round and requests a new decision. Checking again disarms immediately and invalidates older results and unsent batch actions. Already submitted quotes remain until filled/cancelled. Lifecycle changes and errors return the checkbox to checked, and live mode is not persisted. `figgieBot.arm()`/`disarm()` remain equivalent console controls, with `status().dryRun` exposing the current mode.

A completed current decision creates a `local decision` record with `{state, actions, computeMs, roundTripMs, stale}`. Older superseded replies are ignored. Server terminal output reports completed decision compute time and action count. Diagnostic payload limits still apply. Earlier raw recordings do not acquire new decision fields retroactively.

## Actions

The examples below show serialized actions for the browser. Python strategies return a list of typed action objects instead of raw dictionaries; the worker owns this serialization. Actions contain no game lifecycle identifiers. The adapter adds the current match ID, your seat, and counterparties when sending.

```js
// Post a bid or offer.
{kind: "quote", suit: "hearts", side: "bid", price: 8}

// Cancel one side.
{kind: "cancel", suit: "hearts", side: "bid"}

// Buy the current offer (side names the quote you are taking).
{kind: "take", suit: "hearts", side: "offer", price: 8}

// Sell into the current bid.
{kind: "take", suit: "hearts", side: "bid", price: 8}
```

Prices must be integer chips from 1 to 99. `take` must include the quote's current price. The adapter retains quote IDs privately, checks that the original quote has not changed (even at the same price), and supplies the current trade ID to the server. Quote IDs do not enter the engine input or output. Return `[]` from the Python strategy for no action. For low-level debugging only, `figgieBot.execute(action)` still requires an explicit `matchId` and an armed adapter; engine decisions do not.

The adapter derives your seat and counterparties from the current state. It checks connection, active round, chips/cards, own quotes, and current price/trade ID. It paces list execution to one submission per 100ms, preserving the strategy's order. Before each submission it rechecks the originating request version, market revision, game/round, execution epoch, arming state, and maximum decision age. A newer state, disarm, or expiry discards the unsent remainder and logs `batchDiscarded`. Each acceptance revalidates the original private quote ID. Submitted acceptances reserve original cash/cards within the batch; pending fills do not add resources. Repeated acceptances of the same quote and insufficient remaining resources are skipped with `actionSkipped`. Lists are not atomic: some orders may already have been sent when a later one is discarded. The rate limit is configurable in code, not a measured game requirement.

| Action | Socket.IO event | Payload |
| --- | --- | --- |
| quote | `setTradeValue` | `suit`, `type`, `seatId`, `price`, `matchId` |
| cancel | `cancelTrade` | `suit`, `typeArray`, `matchId` |
| take | `completeTrade` | `suit`, `price`, `traderIds: {buyer, seller}`, `matchId`, `tradeId` |

Important incoming events include `onEventSetTradeValue`, `onEventCompleteTrade`, `onEventClearTradeValue`, `onEventCancelTrade`, `onMatchStarted`, `onNewRound`, `onRoundEnded`, and `onReconnectToMatch`.

Execution uses the socket directly. The original UI sometimes makes optimistic store changes after sending; this adapter waits for server updates instead. Validate this behavior against a private live bot game before relying on it for a trading engine. A server rejection may arrive as a game event, and a submitted quote or acceptance can lose a race even after local validation. There is no measured end-to-end latency or fill guarantee.

## Recorded buy/sell validation

The test harness includes four manual executions extracted from `figgie-1793057113390.json` (adapter version 0.1.0): buy spades at 5, sell hearts at 10, buy diamonds at 6, and buy clubs at 4. Each request has a matching `onEventCompleteTrade` confirmation with the same suit, price, counterparties, and quote ID.

`tests/browser/fixtures/recorded-trades.js` retains only the relevant protocol fields and the recording owner's hand/cash. Tests drive the current adapter with engine actions containing no quote IDs and compare its emitted packet to each recorded request. The current tests seed your observed pre-trade hand/cash, supply each recorded quote, and compare emitted acceptance payloads. They do not independently decrypt or replay the game's encrypted player-state payloads.

These cases validate taking offers to buy and taking bids to sell. The recording contains no outgoing `setTradeValue` or `cancelTrade` requests, so it does not validate posting or cancelling quotes against real captured requests. The asynchronous adapter tests reproduce these recorded requests from local Python response actions. They simulate the extension/server transport rather than running an automated live-game session.

Bayesian input additions (schema version 1, backward-compatible defaults):
`playerSeats` is the complete seat roster; `tradeCount` is the full round trade
history length before the newest-first `recentTrades` list is truncated to 30.
Older senders may omit both, but the Bayesian strategy requires them and a fresh
initial deal. The count is an ordinal history cursor, not a timestamp; unchanged
snapshots do not produce new events. Store-history pruning or missed windows
cause the Bayesian strategy to stop decisions until the next round.
