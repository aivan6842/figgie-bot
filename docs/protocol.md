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

Local `snapshot` records capture the current state at attachment and explicit resync. A recording begun mid-round has no earlier event history. Raw payloads may contain encrypted fields; the adapter does not decrypt them. Collections are capped at 200 elements and depth at 12, so this is a diagnostic format, not a lossless network capture.

## Decision interface (market state schema version 1)

An engine implements only `decide(state)`, returning an array of actions synchronously. No `reset`, `onEvent`, or lifecycle callbacks are required. A C++ declaration and types are in `cpp/interface.hpp`; `cpp/wasm_bridge.cpp` performs the object translation.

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
- The C++ arrays use suit order `Spades, Clubs, Diamonds, Hearts`. Missing values translate to `std::optional`. The bridge maps string suit names and action names to/from the enums.
- Inputs are detached from the game store. They contain no match IDs, lifecycle flags, socket metadata, raw payloads, deck, or opponents' hands. The engine may simply ignore time if the strategy does not use it.
- Start with a function that computes from the supplied state. If you later retain internal strategy state, lifecycle resets need an explicit design; this interface currently assumes no such persistent engine state.

### When decide runs

The adapter filters incoming events, then reads the game's store in a microtask after synchronous game listeners finish. Synchronous bursts are batched into one decision using the latest state. Market/quote updates, trade completions, quote removals, timer updates, and transitions into active trading can trigger decisions. Lobby listings and outgoing/local logs do not trigger decisions.

The adapter calls the engine only when the socket is connected, your player is present, and the round is active (not paused, ended, replaying, or spectating). The inspected game uses match state `2` for active trading. Lifecycle handling stays in JavaScript. An engine may attach before the match starts. Evaluation resumes automatically when trading becomes active, but execution is disarmed across lifecycle transitions.

Promises, non-array results, malformed actions, and exceptions fault the engine and disarm execution. Reattach or call `figgieBot.resync()` to clear the fault. The panel and console show errors. `figgieBot.decideNow()` uses the same gating and execution path as incoming events; it can submit actions if armed.

### Debugging decisions

Each `local decision` record contains `{state, actions, computeMs}`. This records the exact detached input and validated output for future replay, without requiring C++ to understand socket messages. `computeMs` measures the call and result validation, not network latency. General diagnostic payload limits still apply. Existing older raw recordings do not acquire these new fields retroactively.

## Actions

Actions contain no game lifecycle identifiers. The adapter adds the current match ID, your seat, and counterparties when sending.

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

Prices must be integer chips from 1 to 99. `take` must include the quote's current price. The adapter retains quote IDs privately, checks that the original quote has not changed (even at the same price), and supplies the current trade ID to the server. Quote IDs do not enter the engine input or output. Return `[]` for no action. For low-level debugging only, `figgieBot.execute(action)` still requires an explicit `matchId` and an armed adapter; engine decisions do not.

The adapter derives your seat and counterparties from the current state. It checks connection, active round, chips/cards, own quotes, and current price/trade ID. It limits execution to one action per 100ms; a burst triggers an error and disarms engine execution instead of queuing stale decisions. Keep the engine to one action per event initially. This rate limit is configurable in code, not a measured game requirement.

| Action | Socket.IO event | Payload |
| --- | --- | --- |
| quote | `setTradeValue` | `suit`, `type`, `seatId`, `price`, `matchId` |
| cancel | `cancelTrade` | `suit`, `typeArray`, `matchId` |
| take | `completeTrade` | `suit`, `price`, `traderIds: {buyer, seller}`, `matchId`, `tradeId` |

Important incoming events include `onEventSetTradeValue`, `onEventCompleteTrade`, `onEventClearTradeValue`, `onEventCancelTrade`, `onMatchStarted`, `onNewRound`, `onRoundEnded`, and `onReconnectToMatch`.

Execution uses the socket directly. The original UI sometimes makes optimistic store changes after sending; this adapter waits for server updates instead. Validate this behavior against a private live bot game before relying on it for a trading engine. A server rejection may arrive as a game event, and a submitted quote or acceptance can lose a race even after local validation. There is no measured end-to-end latency or fill guarantee.

## Recorded buy/sell validation

The test harness includes four manual executions extracted from `figgie-1793057113390.json` (adapter version 0.1.0): buy spades at 5, sell hearts at 10, buy diamonds at 6, and buy clubs at 4. Each request has a matching `onEventCompleteTrade` confirmation with the same suit, price, counterparties, and quote ID.

`tests/recorded-trades.js` retains only the relevant protocol fields and the recording owner's hand/cash. Tests drive the current adapter with engine actions containing no quote IDs and compare its emitted packet to each recorded request. Confirmation tests emulate the game listener applying the observed own state and trade history; they do not independently decrypt or replay the game's encrypted player-state payloads.

These cases validate taking offers to buy and taking bids to sell. The recording contains no outgoing `setTradeValue` or `cancelTrade` requests, so it does not validate posting or cancelling quotes against real captured requests. Full C++/Wasm execution still requires an implemented engine and the Emscripten SDK.
