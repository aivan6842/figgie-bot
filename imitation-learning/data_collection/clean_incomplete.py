"""Preview or delete collector logs without a complete final hand reveal."""

import argparse
import json
from pathlib import Path

from collect import ROOT, complete_reveal


def inspect_log(path):
    """Return True for a complete round, False for an incomplete one, or None for another format."""
    with path.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
        if not isinstance(header, dict) or header.get("schemaVersion") != 2:
            return None
        match_id = header.get("matchId")
        round_id = header.get("round")
        if not isinstance(match_id, str) or type(round_id) is not int:
            return None
        for line in stream:
            entry = json.loads(line)
            if not isinstance(entry, dict):
                return None
            if (entry.get("matchId"), entry.get("round")) != (match_id, round_id):
                return None
            if entry.get("event") == "onRoundEnded" and complete_reveal(entry):
                return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="Directory containing JSONL recordings (default: repository data/).")
    parser.add_argument("--delete", action="store_true",
                        help="Delete incomplete logs. Stop recording before using this option.")
    args = parser.parse_args()
    if not args.data_dir.is_dir():
        parser.error(f"Directory does not exist: {args.data_dir}")

    kept = incomplete = skipped = 0
    for path in sorted(args.data_dir.glob("*.jsonl")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            before = path.stat()
            complete = inspect_log(path)
            after = path.stat()
            changed = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
            )
            if complete is None or changed:
                skipped += 1
                print(f"Skipped {path} (unrecognized format or changed during scan)")
                continue
            if complete:
                kept += 1
                continue
            if args.delete:
                path.unlink()
            incomplete += 1
            print(f"{'Deleted' if args.delete else 'Would delete'} {path}")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            skipped += 1
            print(f"Skipped {path} ({error})")
    print(f"{kept} complete, {incomplete} {'deleted' if args.delete else 'would delete'}, {skipped} skipped.")


if __name__ == "__main__":
    main()
