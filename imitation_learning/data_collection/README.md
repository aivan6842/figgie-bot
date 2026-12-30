# Figgie Playwright collector

`collect.py` opens an isolated Figgie guest session for each worker and creates private Standard games with three Hard bots. Guest sign-ins run one at a time. Game creation and play run concurrently. The observer seat makes no trades. The runner uses the existing recorder and writes JSONL files directly to disk. You can run it without the Chrome extension or the local strategy server.

## Run the collector

From the repository root, install Playwright’s Chromium once.

```bash
uv run --with playwright playwright install chromium
uv run --with playwright python imitation_learning/data_collection/collect.py
```

If you already have Google Chrome installed, skip the Chromium install and pass `--channel chrome`.

```bash
uv run --with playwright python imitation_learning/data_collection/collect.py --channel chrome
```

## Parameters

| Parameter | Default | What it does |
| --- | --- | --- |
| `--workers N` | `4` | Runs up to `N` games in parallel, one per isolated browser context. Use a positive integer. |
| `--games-per-worker N` | `2` | Stops each worker after it saves `N` rounds with complete bot hand reveals. Each round comes from a fresh match. The defaults target eight completed rounds in total. Use `0` for continuous collection. Workers retry indefinitely by default in this mode. |
| `--round-timeout SECONDS` | `420` | Waits this long after the first deal for a round to settle and finish saving. A timeout counts as a worker failure. Use a positive integer. When `--end-round-after` is set, that option controls the initial wait instead. |
| `--end-round-after SECONDS` | Unset | Uses the host’s **End Round** controls if the round is still unsettled after this many seconds, then waits up to 45 seconds for settlement and saving. Use a positive integer. Keep these shorter samples in a separate output directory if you’re collecting full-length training data. |
| `--retries N` | `2` for finite runs, unlimited for continuous runs | Lets each worker retry up to `N` consecutive failures in fresh guest sessions. The count resets when the worker saves a complete round. Use `0` to stop the affected worker on its first failure. |
| `--output PATH` | Repository `data/` | Sets the directory for JSONL recordings and the `diagnostics/` subdirectory. Explicit relative paths resolve from the working directory. |
| `--headed` | Off | Opens visible browser windows so you can watch the sessions. When omitted, Chromium runs headlessly. |
| `--channel NAME` | Playwright’s Chromium | Selects a Playwright browser channel. Use `--channel chrome` for an installed Google Chrome. |
| `-h`, `--help` | | Prints the command-line help and exits. |

## Examples

Collect continuously with four workers.

```bash
uv run --with playwright python imitation_learning/data_collection/collect.py \
  --workers 4 --games-per-worker 0
```

Watch one session save two short rounds and check that it starts a fresh match between them.

```bash
uv run --with playwright python imitation_learning/data_collection/collect.py \
  --workers 1 --games-per-worker 2 --headed \
  --end-round-after 15 --output /tmp/figgie-smoke
```

## Recordings and failures

The runner writes one JSONL file per Figgie match and round. Files contain bot actions and settlement events, including the starting and final hands. Filenames use UTC timestamps and add a numeric suffix when two files would otherwise share a name. A worker counts a round after the recorder saves the log and confirms both hands for all three bots.

When a worker fails, check its error details and any screenshot in `<output>/diagnostics/`. Other workers can keep collecting. Partial recordings stay on disk and may have missing or incomplete hand reveals.

The four-worker live test saved eight rounds with complete reveals using **End Round**. Full-length four-worker collection remains unverified. In a separate unattended test, Figgie returned a session to the lobby without publishing a reveal. The collector detects that condition and retries the affected worker.

## Delete incomplete recordings

Stop collection before deleting files. Preview the cleanup first, then add `--delete` to remove the listed files permanently.

```bash
uv run python imitation_learning/data_collection/clean_incomplete.py
uv run python imitation_learning/data_collection/clean_incomplete.py --delete
```

Use `--data-dir PATH` for recordings stored outside the repository’s `data/` directory. The script checks for an `onRoundEnded` entry with complete starting and final hands for all three bots. It skips unreadable and unrecognized files.
