"""Publish verified live rounds to the imitation-learning corpus."""

from filecmp import cmp
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def _round_key(stream) -> tuple[str, int]:
    header = json.loads(stream.readline())
    if not isinstance(header, dict) or header.get("schemaVersion") != 2:
        raise ValueError("Expected a schema-2 recording")
    match_id, round_number = header.get("matchId"), header.get("round")
    if not isinstance(match_id, str) or not match_id or type(round_number) is not int or round_number < 1:
        raise ValueError("Recording has no valid match and round identity")
    return match_id, round_number


def export_verified(path: Path, directory: Path) -> Path:
    """Publish the original JSONL bytes once per verified live match and round."""
    with path.open("rb") as source:
        key = _round_key(source)
        digest = sha256(json.dumps(key).encode("ascii")).hexdigest()
        destination = directory / f"live-{digest}.jsonl"
        directory.mkdir(parents=True, exist_ok=True)

        # Stage on the destination filesystem so publication is atomic even when
        # the trainer's own recording directory is on a separate filesystem.
        with TemporaryDirectory(prefix=".live-export-", dir=directory) as staging:
            temporary = Path(staging) / destination.name
            source.seek(0)
            with temporary.open("wb") as output:
                shutil.copyfileobj(source, output)
                output.flush()
                os.fsync(output.fileno())
            try:
                # Unlike replace(), link() leaves an existing corpus entry intact.
                os.link(temporary, destination)
            except FileExistsError:
                if not cmp(temporary, destination, shallow=False):
                    raise ValueError(f"Corpus already has different contents for this round: {destination}")
    return destination
