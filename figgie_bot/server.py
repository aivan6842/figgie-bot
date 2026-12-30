#!/usr/bin/env python3
"""Local Python strategy server with transactional strategy state and latest-state cancellation."""
import argparse
import base64
import binascii
import http.server
import json
import math
import os
import pathlib
import selectors
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

from figgie_bot.models.market import MarketState
from figgie_bot.recording import RecordingStore

SUITS = ('spades', 'clubs', 'diamonds', 'hearts')
KINDS = ('quote', 'cancel', 'take')
SIDES = ('bid', 'offer')
MAX_BODY = 65536
MAX_WORKER_BODY = 16 * 1024 * 1024


def integer(n, low=0, high=1000000000):
    if type(n) is not int or not low <= n <= high:
        raise ValueError('Invalid integer in market state')
    return n


def validate_state(state: object) -> None:
    MarketState.from_wire(state)


class Cancelled(RuntimeError):
    pass


class PythonEngine:
    """Cancel obsolete workers; commit strategy checkpoints only for valid current results."""
    def __init__(self, strategy, timeout=10, init_timeout=60, model=None, base_url=None, device='cpu'):
        self.timeout = timeout
        self.init_timeout = init_timeout
        self.strategy = pathlib.Path(strategy).resolve()
        self.command = [sys.executable, '-u', '-m', 'figgie_bot.worker',
                        '--strategy', str(self.strategy), '--device', device]
        if model is not None:
            self.command.extend(['--model', model])
        if base_url is not None:
            self.command.extend(['--base-url', base_url])
        self.process = None
        self.active = None
        self.initializing = None
        self.initialization_error = None
        self.lock = threading.Lock()
        self.checkpoint = None
        self.checkpoint_game = None
        self.sequence = 0
        self.versions = {}
        self.closed = False

    def encode_request(self, state, request_id, client_id):
        validate_state(state)
        match_id = state.get('matchId')
        round_number = state.get('round')
        if match_id is not None and (not isinstance(match_id, str) or not 1 <= len(match_id) <= 100):
            raise ValueError('Invalid match ID')
        if round_number is not None:
            integer(round_number)
        return (json.dumps({'id': request_id, 'game': [client_id, match_id, round_number], 'state': state}, allow_nan=False, separators=(',', ':')) + '\n').encode()

    def tag_request(self, data, request_id):
        return data.replace(b'{"id":0,', f'{{"id":{request_id},'.encode(), 1)

    def decode_response(self, line, request_id):
        reply = json.loads(line)
        if not isinstance(reply, dict) or type(reply.get('id')) is not int or reply['id'] != request_id:
            raise RuntimeError('Python strategy returned an invalid response identity')
        if 'error' in reply:
            raise RuntimeError(reply['error'])
        compute_ms, actions = reply.get('computeMs'), reply.get('actions')
        if type(compute_ms) not in (int, float) or not math.isfinite(compute_ms) or compute_ms < 0:
            raise RuntimeError('Python strategy returned invalid timing')
        if not isinstance(actions, list) or len(actions) > 64:
            raise RuntimeError('Python strategy may produce at most 64 actions per state')
        normalized = []
        for action in actions:
            if not isinstance(action, dict) or action.get('kind') not in KINDS or action.get('suit') not in SUITS or action.get('side') not in SIDES:
                raise RuntimeError('Python strategy returned an invalid action')
            item = {key: action[key] for key in ('kind', 'suit', 'side')}
            if item['kind'] != 'cancel':
                item['price'] = integer(action.get('price'), 1, 99)
            normalized.append(item)
        return {'actions': normalized, 'computeMs': compute_ms}


    @staticmethod
    def stop_process(process):
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdin.close(); process.stdout.close()

    def start_process(self):
        return subprocess.Popen(self.command, cwd=pathlib.Path(__file__).resolve().parents[1],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    def close(self):
        with self.lock:
            self.closed = True
            process, self.process = self.process, None
            for job in (self.active, self.initializing):
                if job is not None:
                    job['cancelled'].set()
                    if job['process'].poll() is None:
                        job['process'].kill()
            if self.active is None and process is not None:
                self.stop_process(process)

    def exchange(self, process, data, request_id, timeout):
        """Exchange one bounded JSON response; the caller owns worker lifetime."""
        started = time.monotonic()
        remaining_data = memoryview(data)
        response = bytearray()
        deadline = started + timeout
        os.set_blocking(process.stdin.fileno(), False)
        os.set_blocking(process.stdout.fileno(), False)
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdin, selectors.EVENT_WRITE)
            selector.register(process.stdout, selectors.EVENT_READ)
            while not response.endswith(b'\n'):
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError('Engine computation timed out; process terminated')
                events = selector.select(left)
                if not events:
                    raise TimeoutError('Engine computation timed out; process terminated')
                for key, _ in events:
                    if key.fileobj is process.stdin:
                        written = os.write(process.stdin.fileno(), remaining_data)
                        if not written:
                            raise RuntimeError('Engine input pipe closed')
                        remaining_data = remaining_data[written:]
                        if not remaining_data:
                            selector.unregister(process.stdin)
                    else:
                        chunk = os.read(process.stdout.fileno(), 4096)
                        if not chunk or len(response) + len(chunk) > MAX_WORKER_BODY:
                            raise RuntimeError('Engine exited or exceeded response limit; see terminal diagnostics')
                        response.extend(chunk)
        result = self.decode_response(response, request_id)
        checkpoint = json.loads(response).get('checkpoint')
        if not isinstance(checkpoint, str):
            raise RuntimeError('Python strategy returned an invalid checkpoint')
        try:
            base64.b64decode(checkpoint, validate=True)
        except (ValueError, binascii.Error) as error:
            raise RuntimeError('Python strategy returned an invalid checkpoint') from error
        result['bridgeMs'] = (time.monotonic() - started) * 1000
        return result, checkpoint

    def initialize(self, job, data):
        """Own initialization independently of the request that first triggered it."""
        success = False
        try:
            data = data.replace(b'{"id":0,', b'{"id":0,"phase":"initialize",', 1)
            _, checkpoint = self.exchange(job['process'], self.tag_request(data, job['id']),
                                          job['id'], self.init_timeout)
            with self.lock:
                if self.closed or job['cancelled'].is_set() or self.initializing is not job:
                    raise Cancelled('Initialization belongs to an obsolete game')
                self.checkpoint = checkpoint
                self.process = job['process']
                success = True
        except Exception as error:
            job['error'] = error
        finally:
            if not success:
                self.stop_process(job['process'])
            with self.lock:
                if self.initializing is job:
                    self.initializing = None
                    self.initialization_error = job['error']
                job['done'].set()

    def decide(self, state, client_id='local', version=None, *, wait_for_initialization=True):
        # Validate first: malformed input must not interrupt valid work.
        data = self.encode_request(state, 0, client_id)
        if not isinstance(client_id, str) or not 1 <= len(client_id) <= 100:
            raise ValueError('Invalid client ID')
        with self.lock:
            if self.closed:
                raise RuntimeError('Bridge is shutting down')
            if version is None:
                version = self.versions.get(client_id, 0) + 1
            integer(version, 1, 9007199254740991)
            if version <= self.versions.get(client_id, 0):
                raise Cancelled('An older request arrived after a newer state')
            self.versions[client_id] = version
            if len(self.versions) > 128:
                del self.versions[next(iter(self.versions))]
            self.sequence += 1
            request_id = self.sequence
            if self.active is not None:
                self.active['cancelled'].set()
                if self.active['process'].poll() is None:
                    self.active['process'].kill()
                self.active = None
                self.process = None
            game = (client_id, state.get('matchId'), state.get('round'))
            if game != self.checkpoint_game:
                if self.initializing is not None:
                    self.initializing['cancelled'].set()
                    self.initializing['process'].kill()
                    self.initializing = None
                self.checkpoint = None
                self.initialization_error = None
                self.checkpoint_game = game
            if self.initialization_error is not None:
                error, self.initialization_error = self.initialization_error, None
                raise error
            if self.checkpoint is None and self.initializing is None:
                # Reuse an idle worker, but never hand it to decisions until init commits.
                process, self.process = self.process, None
                if process is not None and process.poll() is not None:
                    self.stop_process(process)
                    process = None
                init_job = {'id': request_id, 'process': process or self.start_process(),
                            'cancelled': threading.Event(), 'done': threading.Event(), 'error': None}
                self.initializing = init_job
                threading.Thread(target=self.initialize, args=(init_job, data), daemon=True).start()
            init_job = self.initializing
        if init_job is not None:
            if not wait_for_initialization and not init_job['done'].is_set():
                return {'initializing': True, 'actions': [], 'computeMs': 0, 'bridgeMs': 0}
            while not init_job['done'].wait(0.02):
                with self.lock:
                    if self.closed or request_id != self.sequence:
                        raise Cancelled('Request superseded while initializing')
        with self.lock:
            if self.closed:
                raise RuntimeError('Bridge is shutting down')
            if request_id != self.sequence:
                raise Cancelled('Computation superseded by a newer state')
            if init_job is not None and init_job['error'] is not None:
                if self.initialization_error is init_job['error']:
                    self.initialization_error = None
                raise init_job['error']
            if self.process is not None and self.process.poll() is not None:
                self.stop_process(self.process)
                self.process = None
            if self.process is None:
                self.process = self.start_process()
            job = {'id': request_id, 'process': self.process, 'cancelled': threading.Event()}
            self.active = job
            checkpoint_field = json.dumps(self.checkpoint).encode()
            data = data.replace(b'{"id":0,', b'{"id":0,"checkpoint":' + checkpoint_field + b',', 1)
        success = False
        try:
            result, checkpoint = self.exchange(job['process'], self.tag_request(data, request_id),
                                               request_id, self.timeout)
            with self.lock:
                if job['cancelled'].is_set():
                    raise Cancelled('Computation superseded by a newer state')
                self.checkpoint = checkpoint
                success = True
                if self.active is job:
                    self.active = None
            return result
        except Exception:
            if job['cancelled'].is_set():
                raise Cancelled('Computation superseded by a newer state') from None
            raise
        finally:
            if not success:
                with self.lock:
                    if self.active is job:
                        self.active = None
                    if self.process is job['process']:
                        self.process = None
                self.stop_process(job['process'])



def handler_for(engine, recording_store=None):
    if recording_store is None:
        recording_store = RecordingStore(pathlib.Path(__file__).resolve().parents[1] / 'data')

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, body):
            data = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            # No CORS or preflight support: page scripts cannot send this custom header.
            origin = self.headers.get('Origin', '')
            if self.path not in ('/decide', '/record') or self.headers.get('X-Figgie-Bridge') != '1' or (origin and not origin.startswith('chrome-extension://')):
                self.reply(403, {'error': 'Use the Figgie extension relay'})
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                limit = MAX_WORKER_BODY if self.path == '/record' else MAX_BODY
                if not 0 < size <= limit:
                    raise ValueError(f'Request body must be 1..{limit} bytes')
                self.connection.settimeout(10)
                request = json.loads(self.rfile.read(size))
                if self.path == '/record':
                    self.reply(200, recording_store.append(request))
                    return
                print(f"received market state v={request['version']}:\n{json.dumps(request['state'], indent=2)}", flush=True)
                result = engine.decide(request['state'], request['clientId'], request['version'],
                                       wait_for_initialization=False)
                if result.get('initializing'):
                    print('strategy initialization in progress', flush=True)
                else:
                    print(f"decision: {result['computeMs']:.2f}ms compute, {len(result['actions'])} action(s)", flush=True)
                self.reply(200, result)
            except Cancelled as error:
                self.reply(409, {'cancelled': True, 'reason': str(error)})
            except (ValueError, KeyError, TypeError, IndexError) as error:
                self.reply(400, {'error': str(error)})
            except Exception as error:
                self.reply(503, {'error': str(error)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strategy', type=pathlib.Path, help='Python file defining a Strategy class; default: strategies/observe.py')
    parser.add_argument('--model', help='Model ID or local server alias; selects strategies/agentic.py')
    parser.add_argument('--base-url', help='Use llama.cpp chat completions, e.g. http://127.0.0.1:8080/v1 (no API key)')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu', help='Maker PPO inference device (default: cpu)')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--init-timeout', type=float, default=60, help='hard per-game initialization timeout in seconds')
    parser.add_argument('--timeout', type=float, default=10, help='hard computation timeout in seconds')
    args = parser.parse_args()
    if args.base_url is not None:
        url = urlsplit(args.base_url)
        if url.scheme not in ('http', 'https') or not url.hostname or url.query or url.fragment or url.username or url.password:
            parser.error('--base-url must be an HTTP(S) URL without credentials, query, or fragment')
        if not args.model:
            parser.error('--base-url requires --model')
        args.base_url = args.base_url.rstrip('/')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be positive and finite')
    if not math.isfinite(args.init_timeout) or args.init_timeout <= 0:
        parser.error('--init-timeout must be positive and finite')
    strategy = args.strategy or pathlib.Path(__file__).resolve().parents[1] / ('strategies/agentic.py' if args.model else 'strategies/observe.py')
    agentic = pathlib.Path(__file__).resolve().parents[1] / 'strategies/agentic.py'
    if args.model is not None and not args.model.strip():
        parser.error('--model must not be empty')
    if args.model and strategy.resolve() != agentic:
        parser.error('--model is only supported with strategies/agentic.py')
    if strategy.resolve() == agentic:
        if not args.model:
            parser.error('agentic strategy requires --model')
        if not args.base_url and not os.environ.get('OPENAI_API_KEY', '').strip():
            parser.error('agentic strategy requires OPENAI_API_KEY')
    if not strategy.is_file():
        parser.error(f'Python strategy file not found: {strategy}')
    if args.device == 'cuda':
        import torch

        if not torch.cuda.is_available():
            parser.error('--device cuda requires CUDA to be available to PyTorch')
    engine = PythonEngine(strategy, args.timeout, args.init_timeout, model=args.model, base_url=args.base_url,
                          device=args.device)
    description = f'Python: {strategy.resolve()}'
    if args.device == 'cuda':
        description += '\nDevice: cuda'
    if args.model:
        description += f'\nModel: {args.model}'
        description += f'\nEndpoint: {args.base_url or "https://api.openai.com/v1"}'
    try:
        server = http.server.ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(engine))
    except OSError as error:
        parser.exit(1, f'Cannot listen on 127.0.0.1:{args.port}: {error}\n')
    server.daemon_threads = True
    print(f'Figgie strategy server: http://127.0.0.1:{args.port} (Ctrl+C to stop)\n{description}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()

if __name__ == '__main__':
    main()
