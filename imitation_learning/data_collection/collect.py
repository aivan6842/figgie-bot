"""Collect private Figgie bot rounds through isolated Playwright contexts."""

import argparse
import asyncio
import json
import sys
import time
from collections import deque
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from figgie_bot.recording import RecordingStore

FIGGIE = "https://www.figgie.com/play/"
ORIGIN = "https://www.figgie.com"
ROUND_SETTLED = """({ id, allowLobbyCheckAt }) => {
  const state = window.figgieBot?.collectionStatus();
  return ((state?.closedMatch === id ||
    (Date.now() >= allowLobbyCheckAt && state?.inLobby)) && state?.endedMatch !== id &&
    state.pending === 0) ||
    (state?.endedMatch === id && state.pending === 0 && !state.error);
}"""
SUITS = {"spades", "clubs", "diamonds", "hearts"}
RELAY = """
window.addEventListener("message", async event => {
  const data = event.data;
  if (event.source !== window || event.origin !== location.origin ||
      data?.channel !== "figgie-native-v1" || data.kind !== "record" ||
      typeof data.id !== "string") return;
  let result;
  try {
    result = await window.saveFiggieEvent(data.recording);
  } catch {
    result = {error: "Local recording failed", errorCode: "connection"};
  }
  window.postMessage({channel: data.channel, kind: "response", id: data.id, ...result}, location.origin);
});
"""


def complete_reveal(entry):
    bots = [hand for hand in entry.get("revealedHands", []) if hand.get("isBot") is True]
    return (
        entry["event"] == "onRoundEnded"
        and len({hand["seatId"] for hand in bots}) == len(bots) == 3
        and all(
            set(hand.get(field) or {}) == SUITS
            and all(type(count) is int and count >= 0 for count in hand[field].values())
            for hand in bots for field in ("startingHand", "currentHand")
        )
        and all(sum(hand["startingHand"].values()) == 10 for hand in bots)
    )


async def open_lobby(page, display_name):
    from playwright.async_api import TimeoutError as PlaywrightTimeout

    await page.goto(FIGGIE, wait_until="domcontentloaded")
    lobby = page.get_by_text("Create New", exact=True)
    guest = page.get_by_text("Play as Guest", exact=True)
    display = page.get_by_text("Enter your display name", exact=False)
    connection_error = page.get_by_text("Failed to connect to server.", exact=True)

    async def wait_for_screen(options, *, timeout=None):
        await options.or_(connection_error).filter(visible=True).first.wait_for(
            state="visible", timeout=timeout,
        )
        if await connection_error.is_visible():
            raise RuntimeError("Figgie reported that it failed to connect to the server")

    await wait_for_screen(lobby.or_(guest).or_(display))
    if await guest.is_visible():
        await guest.click()
        try:
            await wait_for_screen(lobby.or_(display), timeout=12_000)
        except PlaywrightTimeout:
            if await guest.is_visible():
                await guest.click()
            await wait_for_screen(lobby.or_(display))
    for attempt in range(2):
        if not await display.is_visible():
            break
        await page.locator("#root input:visible").fill(display_name)
        await page.get_by_text("Done", exact=True).click()
        if attempt == 0:
            try:
                await wait_for_screen(lobby, timeout=12_000)
                return
            except PlaywrightTimeout:
                # Guest setup can return to a blank display-name form after Done.
                pass
    await wait_for_screen(lobby)


async def collect_worker(browser, worker, args, store, guest_login):
    from playwright.async_api import TimeoutError as PlaywrightTimeout

    completed = failures = 0
    while args.games_per_worker == 0 or completed < args.games_per_worker:
        context = await browser.new_context()
        errors = deque(maxlen=10)
        saved = {}

        async def save(source, recording):
            frame = source["frame"]
            if frame != source["page"].main_frame or not frame.url.startswith(ORIGIN + "/"):
                raise ValueError("Unexpected recording origin")
            result = await asyncio.to_thread(store.append, recording)
            entry = recording["entry"]
            if entry["event"] == "onRoundEnded":
                key = (recording["matchId"], recording["round"])
                saved[key] = (result["file"], complete_reveal(entry))
            return result

        page = await context.new_page()
        page.set_default_timeout(45_000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            await page.expose_binding("saveFiggieEvent", save)
            await page.add_init_script(RELAY)
            # Avoid overlapping guest sign-ins. Game creation and play stay concurrent.
            async with guest_login:
                await open_lobby(page, "Observer" + uuid4().hex[:8])
            await page.add_script_tag(path=ROOT / "browser" / "adapter.js")
            previous = None
            while args.games_per_worker == 0 or completed < args.games_per_worker:
                game = await asyncio.wait_for(
                    page.evaluate("previous => figgieBot.startCollectionGame(previous)", previous),
                    timeout=240,
                )
                previous = game["matchId"]
                print(f"[worker {worker}] Recording {previous}", flush=True)
                status_args = {"id": previous, "allowLobbyCheckAt": int(time.time() * 1000) + 5000}
                try:
                    await page.wait_for_function(
                        ROUND_SETTLED, arg=status_args,
                        timeout=(args.end_round_after or args.round_timeout) * 1000,
                    )
                except PlaywrightTimeout:
                    if not args.end_round_after:
                        raise
                    # Use the host's normal End Round menu and confirmation.
                    await page.locator('img[src*="hamburger_menu_sequence/menu_btn_"]').last.click()
                    end_round = page.get_by_text("End Round", exact=True).last
                    await end_round.click()
                    await end_round.click()
                    await page.wait_for_function(ROUND_SETTLED, arg=status_args, timeout=45_000)

                outcome = await page.evaluate("figgieBot.collectionStatus()")
                if outcome["endedMatch"] != previous:
                    if outcome["closedMatch"] == previous:
                        raise RuntimeError(f"Figgie closed {previous} before publishing a hand reveal")
                    raise RuntimeError(f"Figgie returned to the lobby before publishing a hand reveal for {previous}")
                filename, complete = saved.pop((previous, game["round"]), ("", False))
                if not complete:
                    raise RuntimeError(f"Missing complete bot hand reveal in {filename or previous}")
                completed += 1
                failures = 0
                print(f"[worker {worker}] Saved {filename} ({completed} complete)", flush=True)
                if completed == args.games_per_worker:
                    await asyncio.wait_for(
                        page.evaluate("id => figgieBot.finishCollectionGame(id)", previous),
                        timeout=60,
                    )
        except Exception as error:
            failures += 1
            diagnostic = args.output / "diagnostics" / f"worker-{worker}-{uuid4().hex[:8]}"
            diagnostic.parent.mkdir(parents=True, exist_ok=True)
            try:
                status = await asyncio.wait_for(
                    page.evaluate("""() => {
                        const adapter = window.figgieBot;
                        if (!adapter) return null;
                        const round = adapter.snapshot();
                        return {
                          ...adapter.status(), collection: adapter.collectionStatus(),
                          matchId: round?.matchId, round: round?.round,
                          timeLeft: round?.timeLeft, paused: round?.paused, ended: round?.ended,
                          recentEvents: adapter.records().slice(-20).map(({at, direction, event}) =>
                            ({at, direction, event}))
                        };
                    }"""),
                    timeout=5,
                )
            except Exception:
                status = None
            exhausted = args.retries is not None and failures > args.retries
            finished = args.games_per_worker > 0 and completed == args.games_per_worker
            retry_delay = None if exhausted or finished else min(5 * failures, 30)
            diagnostic.with_suffix(".json").write_text(
                json.dumps({
                    "error": str(error),
                    "browserErrors": list(errors),
                    "adapter": status,
                    "completed": completed,
                    "consecutiveFailures": failures,
                    "retryDelaySeconds": retry_delay,
                }, indent=2),
                encoding="utf-8",
            )
            try:
                await page.screenshot(path=diagnostic.with_suffix(".png"), timeout=5000)
            except Exception:
                pass
            print(f"[worker {worker}] {error}. See {diagnostic.with_suffix('.json')}", file=sys.stderr, flush=True)
            if retry_delay is None:
                print(f"[worker {worker}] Stopped after {failures} consecutive failures.", file=sys.stderr, flush=True)
                return False
        finally:
            await context.close()
        if failures:
            print(f"[worker {worker}] Retrying in {retry_delay}s.", flush=True)
            await asyncio.sleep(retry_delay)
    return True


async def run(args):
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        raise SystemExit("Install Playwright as shown in imitation_learning/data_collection/README.md")

    store = RecordingStore(args.output)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            headless=not args.headed,
            channel=args.channel,
            args=["--disable-background-timer-throttling", "--disable-renderer-backgrounding"],
        )
        try:
            guest_login = asyncio.Lock()
            results = await asyncio.gather(
                *(collect_worker(browser, worker, args, store, guest_login)
                  for worker in range(1, args.workers + 1))
            )
        finally:
            await browser.close()
    return 0 if all(results) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--games-per-worker", type=int, default=2, help="Use 0 to run until interrupted.")
    parser.add_argument("--round-timeout", type=int, default=420, help="Seconds to wait for a saved round.")
    parser.add_argument("--end-round-after", type=int, help="End the round through the host UI after this many seconds.")
    parser.add_argument("--retries", type=int, help="Consecutive failures to retry per worker (default: 2 for finite runs, unlimited for continuous).")
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--channel", help="Browser channel, such as chrome for installed Google Chrome.")
    args = parser.parse_args()
    if min(args.workers, args.round_timeout) < 1 or args.games_per_worker < 0 or (args.retries is not None and args.retries < 0):
        parser.error("Workers and round timeout must be positive. Games and retries must be nonnegative.")
    if args.retries is None and args.games_per_worker > 0:
        args.retries = 2
    if args.end_round_after is not None and args.end_round_after < 1:
        parser.error("Early round duration must be positive.")
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
