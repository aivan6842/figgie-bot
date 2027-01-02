from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from figgie_bot.recording import RecordingStore
from imitation_learning.strategy_rl.live_export import export_verified


class LiveExportTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.corpus = self.root / "data"

    def recording(self, worker, match_id, round_number=1):
        directory = self.root / worker
        store = RecordingStore(directory)
        events = (
            dict(event="onEventSetTradeValue", actorIsBot=False, payload={"tradeId": "learner-quote"}),
            dict(event="onEventCompleteTrade", actorIsBot=False, payload={"tradeId": "bot-quote"}),
            dict(event="onMatchStateChanged", payload={"matchState": 3}),
            dict(event="onRoundEnded", revealedHands=[]),
        )
        for seq, entry in enumerate(events, 1):
            saved = store.append(dict(matchId=match_id, round=round_number, clientId=worker,
                                      adapterVersion="test", entry=dict(entry, seq=seq)))
        # Each worker has its own recording store and can reuse the same timestamp.
        path = directory / "same-timestamp.jsonl"
        (directory / saved["file"]).rename(path)
        return path

    def test_exports_exact_collector_bytes_and_preserves_distinct_rounds(self):
        sources = [self.recording("one", "same-match"), self.recording("two", "other-match"),
                   self.recording("three", "same-match", round_number=2)]
        originals = [source.read_bytes() for source in sources]
        with ThreadPoolExecutor(max_workers=3) as workers:
            exported = list(workers.map(lambda source: export_verified(source, self.corpus), sources))

        self.assertEqual(set(exported), set(self.corpus.iterdir()))
        self.assertEqual(len(exported), len(set(exported)))
        for source, destination, original in zip(sources, exported, originals):
            self.assertEqual(destination.suffix, ".jsonl")
            self.assertEqual(destination.read_bytes(), original)
            self.assertEqual(source.read_bytes(), original)

    def test_concurrent_retries_publish_one_copy_per_round(self):
        source = self.recording("one", "same-match")
        with ThreadPoolExecutor(max_workers=2) as workers:
            first, second = workers.map(lambda path: export_verified(path, self.corpus), [source, source])

        self.assertEqual(first, second)
        self.assertEqual(list(self.corpus.iterdir()), [first])
        self.assertEqual(first.read_bytes(), source.read_bytes())

    def test_same_round_with_different_contents_cannot_overwrite_the_corpus(self):
        original = self.recording("one", "same-match")
        different = self.recording("two", "same-match")
        destination = export_verified(original, self.corpus)

        with self.assertRaisesRegex(ValueError, "different contents"):
            export_verified(different, self.corpus)

        self.assertEqual(list(self.corpus.iterdir()), [destination])
        self.assertEqual(destination.read_bytes(), original.read_bytes())

    def test_failed_publication_leaves_no_partial_file(self):
        source = self.recording("one", "match")
        with patch("imitation_learning.strategy_rl.live_export.os.link", side_effect=OSError("disk error")):
            with self.assertRaisesRegex(OSError, "disk error"):
                export_verified(source, self.corpus)

        self.assertEqual(list(self.corpus.iterdir()), [])
        self.assertEqual(json.loads(source.read_bytes().splitlines()[0])["matchId"], "match")
