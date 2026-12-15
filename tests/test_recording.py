from concurrent.futures import ThreadPoolExecutor
import datetime
import io
import json
from pathlib import Path
import tempfile
from threading import Barrier
import types
import unittest
from unittest.mock import patch

from figgie_bot.recording import RecordingStore
from figgie_bot.server import handler_for


class RecordingTests(unittest.TestCase):
    def test_record_endpoint_resumes_round_and_deduplicates_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'data'

            def post(store, match_id, seq, round_number=1):
                body = json.dumps({
                    'matchId': match_id, 'round': round_number, 'clientId': 'adapter-1',
                    'entry': {'seq': seq, 'event': 'onRoundEnded', 'payload': {}},
                }).encode()
                handler = handler_for(None, store)
                request = handler.__new__(handler)
                request.path = '/record'
                request.headers = {
                    'Content-Length': str(len(body)),
                    'X-Figgie-Bridge': '1',
                    'Origin': 'chrome-extension://test',
                }
                request.connection = types.SimpleNamespace(settimeout=lambda _: None)
                request.rfile = io.BytesIO(body)
                replies = []
                request.reply = lambda status, payload: replies.append((status, payload))
                request.do_POST()
                status, payload = replies[0]
                self.assertEqual(status, 200, payload)
                return payload['file']

            data.mkdir()
            legacy = data / 'legacy.jsonl'
            old_header = '{"schemaVersion": 1, "matchId": "match-one"}\n'
            legacy.write_text(old_header)
            store = RecordingStore(data)
            first = post(store, 'match-one', 1)
            other = post(store, 'match-two', 2)
            second_round = post(store, 'match-one', 4, 2)
            self.assertEqual(len({first, other, second_round}), 3)
            self.assertRegex(first, r'^\d{4}-\d\d-\d\dT\d\d-\d\d-\d\dZ\.jsonl$')
            store = RecordingStore(data)
            self.assertEqual(post(store, 'match-one', 1), first)
            self.assertEqual(post(store, 'match-one', 3), first)
            header, *entries = map(json.loads, (data / first).read_text().splitlines())
            self.assertEqual(header['matchId'], 'match-one')
            self.assertEqual(header['round'], 1)
            self.assertEqual(post(store, 'match-one', 5, 2), second_round)
            self.assertEqual(legacy.read_text(), old_header)
            self.assertEqual([entry['seq'] for entry in entries], [1, 3])
            self.assertEqual(len(list(data.iterdir())), 4)

    def test_concurrent_rounds_started_in_same_second_get_separate_files(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            store = RecordingStore(data)
            start = Barrier(4)
            timestamp = datetime.datetime(2026, 12, 14, 14, 20, 33, tzinfo=datetime.timezone.utc)

            def record_game(worker):
                match_id = f'match-{worker}'
                start.wait(timeout=10)
                filenames = [
                    store.append({
                        'matchId': match_id, 'round': 1, 'clientId': f'adapter-{worker}',
                        'entry': {'seq': seq, 'event': 'onEventSetTradeValue'},
                    })['file']
                    for seq in (1, 2)
                ]
                return match_id, filenames

            with patch('figgie_bot.recording.datetime.datetime') as clock:
                clock.now.return_value = timestamp
                with ThreadPoolExecutor(max_workers=4) as workers:
                    results = list(workers.map(record_game, range(4)))

            self.assertEqual({path.name for path in data.glob('*.jsonl')}, {
                '2026-12-14T14-20-33Z.jsonl',
                '2026-12-14T14-20-33Z-1.jsonl',
                '2026-12-14T14-20-33Z-2.jsonl',
                '2026-12-14T14-20-33Z-3.jsonl',
            })
            self.assertEqual(len({names[0] for _, names in results}), 4)
            for match_id, names in results:
                self.assertEqual(names[0], names[1])
                header, *entries = map(json.loads, (data / names[0]).read_text().splitlines())
                self.assertEqual(header['matchId'], match_id)
                self.assertEqual([entry['matchId'] for entry in entries], [match_id, match_id])
                self.assertEqual([entry['seq'] for entry in entries], [1, 2])
