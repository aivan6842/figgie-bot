# Browser tests

These tests check the extension without placing orders in a real Figgie game. Nothing in this directory is loaded by the production extension manifest.

- **`adapter.html`** loads the real `browser/adapter.js` into a page with a fake Figgie store, socket, and local strategy transport. It checks market-state normalization, automatic connection/retry, dry run, async results, superseded computations, the dry-run/live widget toggle, disarming, paced multi-action execution, stale-batch/resource checks, timer filtering, and four recorded buy/sell packet mappings.
- **`relay.html`** loads the real extension relay/background scripts with mock Chrome APIs and fetch responses. It checks request routing, allowed senders, version ordering, and the distinction between retryable connection failures and strategy errors.
- **`fixtures/recorded-trades.js`** contains reduced protocol examples, with names, credentials, and opponents' hands omitted.

The HTML documents were formerly called test *harnesses*. A harness is simply the environment needed to run a test: here, a browser document containing the mock game/server and assertions. They belong under tests because they exist only to exercise production code.

## Run in Chrome/Chromium

From the repository root:

```bash
uv run python tests/browser/run_chrome.py
```

The runner serves the repository temporarily on localhost, opens both pages headlessly, and reports the assertions. Chrome/Chromium must be installed.

For manual inspection:

```bash
uv run python -m http.server 8000
```

Open `http://localhost:8000/tests/browser/adapter.html` or `http://localhost:8000/tests/browser/relay.html`. Each page prints `ALL PASSED` or a failure.

## Run without Chrome (optional, Linux)

If `libjavascriptcoregtk-4.1.so.0` is installed:

```bash
uv run python tests/browser/run_jsc.py
uv run python tests/browser/run_jsc.py tests/browser/relay.html
```

This runs the same JavaScript assertions using a simulated DOM and virtual timers. It does not verify real rendering, extension permissions/isolation, HTTP transport, or the live game. Python server tests run separately with `uv run python -m unittest discover -s tests -v`.
