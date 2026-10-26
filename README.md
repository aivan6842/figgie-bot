# Figgie bot

A browser adapter for Figgie, with a visible activity panel, event recordings, and an interface for a future C++/WebAssembly engine. **No trading strategy or C++ engine is included.** No npm dependencies, build step, or local server are needed to use the adapter.

## Run it in Chrome

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked**, then select this repository's **`browser` directory**.
3. Open or reload <https://www.figgie.com/play/>. Log in and enter a private game with bots.
4. Look for the **Figgie bot · adapter** panel at the bottom right.
5. Make a bid or offer. **Received** should increase as game events arrive; **Sent** should increase when you submit trading actions. Expand **Recent events** for event names.
6. Click **Download recording** to save the retained events as JSON.

The panel begins in **Observation / dry run** mode. Installing it does not submit trades. The game keeps its own connection; the adapter attaches listeners to it.

Alternatively, save the entire contents of `browser/adapter.js` as a DevTools **Sources → Snippets** snippet and run it on the game page. Run it again after refreshing the page. This is also useful if your browser does not support the extension's `MAIN` execution world. Do not run it in an extension's isolated console context.

## Update the browser adapter

Changes to `browser/adapter.js` or the C++ interface do not automatically update a running browser tab. For adapter changes, no C++ rebuild is needed:

1. Download any recording you want to keep; refreshing clears the in-memory log.
2. Open `chrome://extensions` and click **Reload** on **Figgie Bot Adapter**. Make sure the loaded extension points at this repository's `browser` directory.
3. Refresh the Figgie game tab.
4. Choose the game's top-level page context in DevTools and verify:

   ```js
   figgieBot.version       // Expected for this release: "0.2.1"
   figgieBot.marketState() // Capital S; null until your player state is available
   ```

If `marketState` is not a function, an older adapter is still loaded or DevTools is in the wrong execution context. If using a DevTools snippet instead of the extension, replace the snippet's contents with the latest `browser/adapter.js`, then run it again. Repeated injection removes the previous adapter's listeners and panel.

Refreshing also unloads any manually attached engine. Load and attach the engine again using the steps below.

## Inspect it in the console

Choose the game's top-level page context in DevTools:

```js
figgieBot.status()          // Connection, counters, execution state, lookup errors
figgieBot.marketState()     // Exact input to decide(state)
figgieBot.snapshot()        // Adapter diagnostics, including lifecycle metadata
figgieBot.config.console = true // Log each retained event to DevTools
figgieBot.records()         // Detached copy of retained records
figgieBot.download()        // Download JSON
figgieBot.disarm()          // Disable sending, keep observing
figgieBot.stop()            // Remove adapter listeners and panel; leave game connected
```

Counters are totals since injection; clearing the log clears retained records and the dropped-record count. The newest 5,000 records are retained by default; exports report how many older records were dropped. A truncated recording is not a complete replay. Download periodically during long sessions.

Outgoing logging observes the game's actions as well as adapter submissions. A sent event is **not a confirmed fill**. Socket.IO acknowledgements are not captured by catch-all listeners. See [Socket.IO's client API](https://socket.io/docs/v4/client-api/).

## Engine interface

Your engine has one job:

```cpp
std::vector<figgie::Action> figgie::decide(const figgie::MarketState& state);
```

Types are declared in [`cpp/interface.hpp`](cpp/interface.hpp). Implement the function in your own source file. The adapter handles starting/ending rounds, pauses, sockets, and execution. The engine receives your hand/cash, four suits' quotes, the newest 30 public trades, and time remaining. It returns quotes, cancellations, or quote acceptances. Return an empty vector to do nothing.

A JavaScript test double uses exactly the same boundary:

```js
figgieBot.setEngine({
  decide(state) {
    console.log("Decision input:", state);
    return []; // No strategy implemented.
  }
});
```

You can attach before the game starts. The adapter waits until you are playing an active round, then calls `decide` when relevant market or timer events arrive. It automatically pauses evaluation outside trading. Calls are synchronous, with synchronous event bursts batched into one decision using the latest state. Engine exceptions or malformed results disable evaluation until you attach again or call `figgieBot.resync()`.

Inspect the exact input with `figgieBot.marketState()`. Manually evaluate once with `figgieBot.decideNow()`. Every call creates a `local` **decision** record containing the input, returned actions, and computation time; proposed actions are also logged. The panel shows the decision count and last computation duration. These local measurements exclude network time.

Engine attachment starts in **dry run**. No actions are sent until you explicitly call `figgieBot.arm()` in an active game. Round/lifecycle changes disarm execution; evaluation resumes automatically in dry run when trading becomes active. `figgieBot.disarm()` disables execution while continuing evaluation. `figgieBot.setEngine(null)` detaches the engine.

### Install and activate Emscripten

A C++ build requires `em++`. Install the SDK once:

```bash
git clone https://github.com/emscripten-core/emsdk.git ~/Desktop/emsdk
cd ~/Desktop/emsdk
./emsdk install latest
./emsdk activate latest
source ./emsdk_env.sh
em++ --version
```

In each new build terminal, activate the installed SDK:

```bash
source ~/Desktop/emsdk/emsdk_env.sh
```

See the [official installation instructions](https://emscripten.org/docs/getting_started/downloads.html). If you installed the SDK elsewhere, use that directory's `emsdk_env.sh`.

### Build or rebuild the C++ engine

[`cpp/wasm_bridge.cpp`](cpp/wasm_bridge.cpp) translates the browser's objects to C++ types and your returned actions back to JavaScript. It contains no strategy. Create your own source implementing `figgie::decide`, then build it:

```bash
cd ~/Desktop/figgie-bot
bash tools/build_wasm.sh path/to/your/engine.cpp
```

Replace the source path with your actual implementation. For example, use `cpp/engine.cpp` if you create your engine there. **Do not pass `cpp/wasm_bridge.cpp`**: the build script already compiles it. No engine implementation is shipped, so compiling the bridge alone is not enough.

Run the same build command after changes to the C++ engine, `cpp/interface.hpp`, or `cpp/wasm_bridge.cpp`. It produces a single `dist/engine.js` loader with embedded Wasm. Generated files in `dist` are ignored by Git.

### Load a new engine build in the browser

You do not need to reload the extension or game for engine-only changes:

1. In the game's console, detach the previous engine:

   ```js
   figgieBot.setEngine(null);
   ```

2. Rebuild using the command above.
3. In DevTools **Sources → Snippets**, create or update an engine-loader snippet by copying the entire newly generated `dist/engine.js` into it. Run it in the game page context. Rebuilding the file on disk does not update a copied snippet automatically.
4. Create a fresh Wasm instance and attach it:

   ```js
   globalThis.figgieEngine = await createFiggieEngine();
   figgieBot.setEngine(globalThis.figgieEngine);
   figgieBot.status();
   ```

5. The engine starts in **dry run**. Inspect the decision logs or call `figgieBot.decideNow()`. To enable execution in your private game, call `figgieBot.arm()` explicitly.

The adapter extension does not automatically load an engine yet. Browser CSP can restrict Wasm compilation even when JavaScript snippets work. Full Wasm compilation and loading must be verified with Emscripten and the game browser.

For a different future Wasm wrapper that accepts/returns JSON strings, use `figgieBot.setEngineJson(decideJson)`. It receives serialized market state and must synchronously return a JSON array string. The supplied Embind bridge uses objects directly and needs no JSON wrapper.

See [the full input/output contract](docs/protocol.md).

## Verify locally

```bash
python3 tools/test_browser.py
```

This uses installed Chrome/Chromium and a temporary localhost test server, with no package installation. It tests a **simulated** Socket.IO connection, not the live Figgie service. You can also serve the repository with `python3 -m http.server 8000` and open `http://localhost:8000/tests/harness.html`.

On Linux with `libjavascriptcoregtk-4.1.so.0` installed, `python3 tools/test_runtime.py` runs the same assertions with a mock DOM and virtual timers. This works in environments that cannot launch Chrome or bind localhost; it does not verify actual rendering or extension injection.

The production adapter was derived from the supplied `index-d50aec6c2f33a137a6664a207bf1cbfa.js`. Figgie has no stable integration API here; future bundles can change module IDs and message shapes. Follow the troubleshooting guidance in [docs/protocol.md](docs/protocol.md).

Recordings include game data and may include player names and encrypted player-state fields. Common credential fields are omitted recursively; that is not a guarantee against every possible future secret field. Keep recordings private. The adapter has no analytics, network client, or external asset dependencies.
