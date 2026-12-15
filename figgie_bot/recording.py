"""Append browser recordings to one JSON Lines file per Figgie round."""
import datetime
import itertools
import json
import threading


class RecordingStore:
    def __init__(self, directory):
        self.directory = directory
        self.lock = threading.Lock()
        self.paths = None
        self.sequences = {}

    def append(self, request):
        match_id = request['matchId']
        round_number = request['round']
        client_id = request['clientId']
        entry = request['entry']
        if (not isinstance(match_id, str) or not 0 < len(match_id) <= 100
                or type(round_number) is not int or round_number < 1
                or not isinstance(client_id, str) or not 0 < len(client_id) <= 100
                or not isinstance(entry, dict) or type(entry.get('seq')) is not int
                or entry['seq'] < 1 or not isinstance(entry.get('event'), str)):
            raise ValueError('Invalid recording entry')

        game_round = (match_id, round_number)
        row = dict(entry, matchId=match_id, round=round_number, clientId=client_id)
        line = json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n'
        with self.lock:
            if self.paths is None:
                self.paths = {}
                for path in sorted(self.directory.glob('*.jsonl')):
                    with path.open(encoding='utf-8') as file:
                        try:
                            header = json.loads(file.readline())
                        except ValueError:
                            continue
                    if (isinstance(header, dict) and header.get('schemaVersion') == 2
                            and isinstance(header.get('matchId'), str)
                            and type(header.get('round')) is int):
                        self.paths[header['matchId'], header['round']] = path
            path = self.paths.get(game_round)
            if path is None:
                self.directory.mkdir(parents=True, exist_ok=True)
                now = datetime.datetime.now(datetime.timezone.utc)
                stamp = now.strftime('%Y-%m-%dT%H-%M-%SZ')
                for number in itertools.count():
                    suffix = f'-{number}' if number else ''
                    path = self.directory / f'{stamp}{suffix}.jsonl'
                    try:
                        with path.open('x', encoding='utf-8') as file:
                            file.write(json.dumps({
                                'schemaVersion': 2, 'matchId': match_id, 'round': round_number,
                                'adapterVersion': request.get('adapterVersion'),
                                'startedAt': now.isoformat(),
                            }) + '\n')
                    except FileExistsError:
                        continue
                    break
                self.paths[game_round] = path

            if game_round not in self.sequences:
                sequences = {}
                with path.open('r+b') as file:
                    file.readline()
                    while True:
                        offset = file.tell()
                        saved_line = file.readline()
                        if not saved_line:
                            break
                        if not saved_line.endswith(b'\n'):
                            file.truncate(offset)
                            break
                        saved = json.loads(saved_line)
                        sequences[saved['clientId']] = saved['seq']
                self.sequences[game_round] = sequences
            sequences = self.sequences[game_round]
            if entry['seq'] > sequences.get(client_id, 0):
                data = line.encode()
                with path.open('ab', buffering=0) as file:
                    offset = file.tell()
                    try:
                        if file.write(data) != len(data):
                            raise OSError('Incomplete recording write')
                    except OSError:
                        file.truncate(offset)
                        raise
                sequences[client_id] = entry['seq']
            return {'file': path.name}
