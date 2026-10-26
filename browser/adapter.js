/* Figgie browser bridge. No strategy or C++ engine is included. */
(() => {
  "use strict";
  globalThis.figgieBot?.stop?.();

  const VERSION = "0.2.1";
  const SUITS = ["spades", "clubs", "diamonds", "hearts"];
  const OUTGOING = new Set(["setTradeValue", "completeTrade", "cancelTrade", "clearTradeValues", "setLastSoldFor"]);
  const INCOMING = /^on(Event|Match|NewRound|Round|Reconnect|PlayerMatch|Bot|Decrement|Increment|Host|WaitingRoom|Spectator)/;
  const DECISION_EVENTS = new Set([
    "onEventSetTradeValue", "onEventCompleteTrade", "onEventClearTradeValue", "onEventCancelTrade",
    "onDecrementTimer", "onIncrementTimer", "onMatchStarted", "onNewRound", "onMatchRestarted",
    "onReconnectToMatch", "onEventTogglePause", "onEventToggleReplayMode", "onMatchStateChanged",
    "onEventUpdatePlayerInfo", "onRoundEnded"
  ]);
  const SECRET = /session|ticket|token|password|email|playfab|achievement|avatar|frameurl/i;
  const config = { socketModuleId: 1303, storeModuleId: 1261, maxRecords: 5000, console: false };
  let running = true, socket = null, store = null, engine = null, armed = false;
  let warning = "Waiting for the game's socket…", bound = [], records = [], sequence = 0;
  let received = 0, sent = 0, dropped = 0, lastEvent = null, matchId = null, ready = false;
  let lastActionAt = -Infinity, round = null, faulted = false, decisionQueued = false;
  let decisions = 0, lastDecisionMs = null;
  const subscribers = new Set();
  const startedAt = new Date().toISOString();
  const startedPerf = performance.now();

  // Record detached values, omit credentials, cap depth and large collections.
  function clean(value, depth = 0, seen = new WeakSet()) {
    if (value == null || typeof value === "string" || typeof value === "boolean") return value;
    if (typeof value === "number") return Number.isFinite(value) ? value : null;
    if (typeof value !== "object") return undefined;
    if (depth > 12) return "[depth limit]";
    if (seen.has(value)) return "[circular]";
    seen.add(value);
    const result = Array.isArray(value) ? value.slice(0, 200).map(v => clean(v, depth + 1, seen)) : {};
    if (!Array.isArray(value)) for (const key of Object.keys(value).slice(0, 200)) {
      if (!SECRET.test(key)) result[key] = clean(value[key], depth + 1, seen);
    }
    seen.delete(value);
    return result;
  }

  function snapshot() {
    if (!store) return null;
    const me = store.user?.playfabId == null ? null : store.players?.find(p => p.playfabId === store.user.playfabId);
    return clean({
      matchId: store.matchId, round: store.currentRound,
      paused: store.isPaused, ended: store.isRoundEnded, replay: store.isReplayMode,
      spectator: store.user?.isSpectator, timeLeft: store.timeLeftInMatch,
      self: me ? { seatId: me.seatId, chipCount: me.chipCount, currentHand: me.currentHand } : null,
      quotes: store.tradeRow,
      recentTrades: store.tradeHistory?.filter(t => t.type === "trade").slice(0, 30).map(t => ({
        suit: t.suit, price: t.price, buyer: t.buyer?.seatId, seller: t.seller?.seatId, timestamp: t.timestamp
      })),
      // Never expose opponents' hidden hands or the deck to the engine.
      players: store.players?.map(p => ({ seatId: p.seatId, isBot: p.isBot, chipCount: p.chipCount }))
    });
  }

  // The only input to decide(). Lifecycle and socket details stay in the adapter.
  function marketState() {
    const s = snapshot();
    if (!s?.self) return null;
    const quote = q => q?.seatId != null && Number.isInteger(q.price) ? {
      seatId: q.seatId, price: q.price
    } : null;
    return {
      schemaVersion: 1,
      self: { seatId: s.self.seatId, cash: s.self.chipCount,
        hand: Object.fromEntries(SUITS.map(suit => [suit, s.self.currentHand?.[suit] ?? 0])) },
      quotes: Object.fromEntries(SUITS.map(suit => [suit, {
        bid: quote(s.quotes?.[suit]?.bid), offer: quote(s.quotes?.[suit]?.offer),
        lastPrice: s.quotes?.[suit]?.lastSoldFor ?? null
      }])),
      recentTrades: (s.recentTrades ?? []).map(t => ({
        suit: t.suit, price: t.price, buyer: t.buyer ?? null, seller: t.seller ?? null,
        timeRemainingSeconds: t.timestamp ?? null
      })),
      timeRemainingSeconds: s.timeLeft ?? null
    };
  }

  function playable() {
    const s = snapshot();
    return !!(running && socket?.connected && s?.matchId && s.self &&
      !s.paused && !s.ended && !s.replay && !s.spectator &&
      store.matchState === 2);
  }

  function updateReadiness() {
    syncMatch();
    ready = !faulted && playable();
    if (!ready) disarm();
  }

  function validateAction(action) {
    if (!action || typeof action !== "object" || Array.isArray(action)) throw new Error("Each action must be an object.");
    if (!SUITS.includes(action.suit)) throw new Error("Invalid suit.");
    if (!["quote", "cancel", "take"].includes(action.kind)) throw new Error("Unknown action kind.");
    if (!["bid", "offer"].includes(action.side)) throw new Error("Invalid quote side.");
    if (action.kind !== "cancel" && (!Number.isInteger(action.price) || action.price < 1 || action.price > 99)) throw new Error("Price must be an integer from 1 to 99.");
  }

  function decide() {
    updateReadiness();
    if (!engine || !ready) return [];
    const state = marketState();
    // Detach the log input before user code can mutate it.
    const loggedState = clean(state);
    const contextMatch = matchId, contextRound = round;
    // Keep the original quote identities private, including same-price replacements.
    const executionQuotes = snapshot().quotes;
    const started = performance.now();
    const actions = engine.decide(state);
    if (!Array.isArray(actions)) throw new Error("decide(state) must synchronously return an array of actions (use [] for no action).");
    actions.forEach(validateAction);
    lastDecisionMs = performance.now() - started;
    decisions++;
    record("local", "decision", { state: loggedState, actions, computeMs: lastDecisionMs });
    for (const action of actions) {
      record("local", "proposedAction", action);
      if (armed) {
        if (store.matchId !== contextMatch || store.currentRound !== contextRound) throw new Error("Game changed during decision.");
        // Context comes from the adapter, never from the trading engine.
        execute({ ...action, matchId: contextMatch }, executionQuotes);
      }
    }
    return actions;
  }

  function record(direction, event, payload) {
    const entry = { seq: ++sequence, at: new Date().toISOString(), elapsedMs: performance.now() - startedPerf, direction, event, payload: clean(payload) };
    records.push(entry);
    if (records.length > config.maxRecords) { records.shift(); dropped++; }
    if (direction === "in") received++;
    if (direction === "out") sent++;
    lastEvent = entry;
    if (config.console) console.debug("[figgieBot]", entry);
    for (const fn of subscribers) { try { fn(entry); } catch (error) { console.error("[figgieBot] subscriber", error); } }
    return entry;
  }

  function disarm() { armed = false; }
  function fail(error) {
    disarm(); ready = false; faulted = true; warning = String(error?.message || error);
    record("local", "adapterError", { message: warning });
    console.error("[figgieBot]", warning);
  }

  function dispatch(name, args) {
    if (!INCOMING.test(name)) return;
    record("in", name, args.length === 1 ? args[0] : args);
    if (!DECISION_EVENTS.has(name)) return;
    if (["onMatchStarted", "onNewRound", "onMatchRestarted", "onReconnectToMatch", "onEventTogglePause", "onEventToggleReplayMode", "onRoundEnded"].includes(name)) disarm();
    // Batch synchronous server events and read the store after game listeners run.
    if (decisionQueued) return;
    decisionQueued = true;
    const source = socket;
    queueMicrotask(() => {
      decisionQueued = false;
      if (!running || socket !== source) return;
      try { decide(); } catch (error) { fail(error); }
    });
  }

  function syncMatch() {
    if ((store?.matchId ?? null) !== matchId || (store?.currentRound ?? null) !== round) {
      disarm(); matchId = store?.matchId ?? null; round = store?.currentRound ?? null; ready = false;
      record("local", "matchChanged", { matchId });
    }
  }

  function unbind() {
    if (!socket) return;
    socket.offAny(onIncoming);
    socket.offAnyOutgoing?.(onOutgoing);
    for (const [name, fn] of bound) socket.off(name, fn);
    bound = [];
  }
  const onIncoming = (name, ...args) => dispatch(name, args);
  const onOutgoing = (name, ...args) => {
    if (OUTGOING.has(name)) record("out", name, args.length === 1 ? args[0] : args);
  };

  function bind(next) {
    unbind(); disarm(); ready = false; socket = next;
    socket.onAny(onIncoming);
    socket.onAnyOutgoing?.(onOutgoing);
    const lifecycle = (name, fn) => { socket.on(name, fn); bound.push([name, fn]); };
    lifecycle("connect", () => { warning = ""; disarm(); ready = false; record("local", "connected", {}); });
    lifecycle("disconnect", reason => { disarm(); ready = false; record("local", "disconnected", { reason }); });
    lifecycle("connect_error", error => fail(error));
    warning = "";
    record("local", "attached", { connected: socket.connected, outgoingLogging: !!socket.onAnyOutgoing });
    record("local", "snapshot", snapshot());
    console.info("[figgieBot] Attached. Observation mode; use figgieBot in the console.");
  }

  function poll() {
    try {
      if (typeof globalThis.__r !== "function") {
        warning = "Metro runtime unavailable. Open the Figgie game page."; return;
      }
      const connection = globalThis.__r(config.socketModuleId)?.connectSocket;
      const next = connection?.getSocket?.();
      store = globalThis.__r(config.storeModuleId)?.getGameStore?.() ?? null;
      if (!next?.onAny || !next?.offAny) {
        if (socket) { unbind(); socket = null; disarm(); ready = false; }
        warning = "Socket not ready. Log in and enter a game."; return;
      }
      if (next !== socket) bind(next);
      updateReadiness();
    } catch (error) {
      warning = `Bundle lookup failed: ${error.message}. See docs/protocol.md for module IDs.`;
      disarm();
    }
  }

  function execute(action, expectedQuotes) {
    if (!running || !armed) throw new Error("Execution is disabled. Call arm() explicitly in your private bot game.");
    validateAction(action);
    const s = snapshot();
    if (!playable() || !ready || !s?.matchId || !s.self || s.paused || s.ended || s.replay || s.spectator) {
      throw new Error("Cannot trade: disconnected, unsynchronized, or no active player round.");
    }
    if (action.matchId !== s.matchId) throw new Error("Action matchId is stale or missing.");
    if (!SUITS.includes(action.suit)) throw new Error("Invalid suit.");
    if (performance.now() - lastActionAt < 100) throw new Error("Action rate limit: at most 10 actions/second.");
    const { suit } = action;
    let event, payload;
    if (action.kind === "quote") {
      if (!["bid", "offer"].includes(action.side) || !Number.isInteger(action.price) || action.price < 1 || action.price > 99) throw new Error("Invalid quote.");
      if (action.side === "offer" && !(s.self.currentHand?.[suit] > 0)) throw new Error("No card to offer.");
      if (action.side === "bid" && action.price > s.self.chipCount) throw new Error("Insufficient chips.");
      event = "setTradeValue";
      payload = { suit, type: action.side, price: action.price, seatId: s.self.seatId, matchId: s.matchId };
    } else if (action.kind === "cancel") {
      if (!["bid", "offer"].includes(action.side)) throw new Error("Invalid cancellation side.");
      event = "cancelTrade";
      payload = { suit, typeArray: [action.side], matchId: s.matchId };
    } else if (action.kind === "take") {
      if (!["bid", "offer"].includes(action.side)) throw new Error("Invalid quote side to take.");
      const quote = s.quotes?.[suit]?.[action.side];
      const expected = (expectedQuotes ?? s.quotes)?.[suit]?.[action.side];
      if (!quote || typeof quote.tradeId !== "string" || !quote.tradeId || quote.tradeId === "no_trade_id_set" ||
          !expected || quote.tradeId !== expected.tradeId || quote.seatId !== expected.seatId ||
          quote.price !== expected.price || quote.price !== action.price ||
          quote.seatId == null || quote.seatId === s.self.seatId) throw new Error("Quote is stale, missing, or your own.");
      if (!Number.isInteger(quote.price) || quote.price < 1 || quote.price > 99) throw new Error("Invalid market price.");
      const buying = action.side === "offer";
      if (buying ? s.self.chipCount < quote.price : !(s.self.currentHand?.[suit] > 0)) throw new Error("Insufficient chips or cards.");
      event = "completeTrade";
      payload = { suit, price: quote.price, matchId: s.matchId, tradeId: quote.tradeId,
        traderIds: { buyer: buying ? s.self.seatId : quote.seatId, seller: buying ? quote.seatId : s.self.seatId } };
    } else throw new Error("Unknown action kind.");
    lastActionAt = performance.now();
    socket.emit(event, payload);
    record("local", "actionSubmitted", { event, payload });
    // Submission is not a fill. Only server events confirm trades.
    return payload;
  }

  const host = document.createElement("div");
  host.id = "figgie-bot-panel";
  const shadow = host.attachShadow({ mode: "open" });
  shadow.innerHTML = `<style>
    :host{all:initial;position:fixed;bottom:14px;right:14px;z-index:2147483647;font:13px/1.5 system-ui;color:#e5e7eb}
    section{width:325px;background:#111827;border:1px solid #475569;border-radius:10px;padding:14px;box-shadow:0 6px 30px #0006}
    strong{font-size:15px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 monospace;max-height:150px;overflow:auto}
    button{background:#334155;color:white;border:0;border-radius:4px;padding:6px 9px;margin:3px;cursor:pointer}
    #status{color:#7dd3fc}small{color:#aab7c8}
  </style><section><strong>Figgie bot · adapter</strong><div id="status"></div><pre id="stats"></pre>
    <button id="download">Download recording</button><button id="clear">Clear log</button><button id="stop">Stop</button>
    <details><summary>Recent events</summary><pre id="recent"></pre></details><small>No trading engine loaded.</small></section>`;
  document.documentElement.append(host);
  const el = id => shadow.getElementById(id);
  function render() {
    const connected = !!socket?.connected;
    el("status").textContent = warning || `${connected ? "● Connected" : "○ Disconnected"} · ${armed ? "EXECUTION ARMED" : "Observation / dry run"}`;
    el("stats").textContent = `Received: ${received}   Sent: ${sent}\nStored: ${records.length}   Dropped: ${dropped}\nDecisions: ${decisions}  Last: ${lastDecisionMs == null ? "—" : lastDecisionMs.toFixed(2) + "ms"}\nMatch: ${matchId || "none"}\nTransport: ${socket?.io?.engine?.transport?.name || "unknown"}\nLast: ${lastEvent?.event || "waiting"}`;
    el("recent").textContent = records.slice(-8).map(r => `${r.seq} ${r.direction} ${r.event}`).join("\n");
    shadow.querySelector("small").textContent = engine ? `Engine attached · ${ready ? "synchronized" : faulted ? "error; inspect console" : "waiting for active round"}` : "No trading engine loaded.";
  }
  function download() {
    const data = { schemaVersion: 1, adapterVersion: VERSION, startedAt, exportedAt: new Date().toISOString(), dropped, records };
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url; a.download = `figgie-${Date.now()}.json`; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function resync() {
    disarm(); faulted = false; warning = ""; updateReadiness();
    const state = marketState();
    if (state) record("local", "marketState", state);
    return state;
  }
  const api = {
    version: VERSION, config, snapshot, marketState,
    status: () => ({ running, connected: !!socket?.connected, armed, ready, decisions, lastDecisionMs, received, sent, dropped, warning }),
    records: () => records.map(entry => clean(entry)), download,
    clear() { records = []; dropped = 0; },
    subscribe(fn) { subscribers.add(fn); return () => subscribers.delete(fn); },
    setEngine(next) {
      if (next != null && typeof next.decide !== "function") throw new Error("Engine needs decide(state).");
      disarm(); engine = next; resync();
    },
    setEngineJson(decideJson) {
      if (typeof decideJson !== "function") throw new Error("Expected a synchronous function from JSON string to JSON string.");
      this.setEngine({ decide(state) {
        const result = decideJson(JSON.stringify(state));
        if (typeof result !== "string") throw new Error("JSON engine must return a JSON string synchronously.");
        return JSON.parse(result);
      } });
    },
    decideNow() { try { return decide(); } catch (error) { fail(error); throw error; } },
    resync,
    arm() {
      if (!engine) throw new Error("Attach an engine first.");
      resync();
      if (!ready) throw new Error("Wait for an active player round before arming.");
      armed = true;
    },
    disarm, execute,
    stop() {
      disarm(); running = false; unbind(); clearInterval(pollTimer); clearInterval(renderTimer);
      subscribers.clear(); host.remove(); console.info("[figgieBot] Stopped; game connection left intact.");
    }
  };
  globalThis.figgieBot = api;
  el("download").onclick = download;
  el("clear").onclick = api.clear;
  el("stop").onclick = api.stop;
  const pollTimer = setInterval(poll, 1000);
  const renderTimer = setInterval(render, 250);
  poll(); render();
})();
