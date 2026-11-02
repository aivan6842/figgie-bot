#!/usr/bin/env python3
"""Local Python strategy server with latest-state cancellation."""
import argparse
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

SUITS = ('spades', 'clubs', 'diamonds', 'hearts')
KINDS = ('quote', 'cancel', 'take')
SIDES = ('bid', 'offer')
MAX_BODY = 65536


def integer(n, low=0, high=1000000000):
    if type(n) is not int or not low <= n <= high:
        raise ValueError('Invalid integer in market state')
    return n


def validate_time(value):
    if value is not None and (type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1000000):
        raise ValueError('Invalid remaining time')


def validate_state(state):
    if not isinstance(state, dict) or type(state.get('schemaVersion')) is not int or state['schemaVersion'] != 1:
        raise ValueError('Unsupported market state schema')
    me = state['self']
    integer(me['seatId'], high=4)
    integer(me['cash'])
    for suit in SUITS:
        integer(me['hand'][suit], high=40)
        market = state['quotes'][suit]
        for side in SIDES:
            quote = market[side]
            if quote is not None:
                integer(quote['seatId'], high=4)
                integer(quote['price'], 1, 99)
        if market['lastPrice'] is not None:
            integer(market['lastPrice'], 1, 99)
    validate_time(state['timeRemainingSeconds'])
    trades = state['recentTrades']
    if not isinstance(trades, list) or len(trades) > 30:
        raise ValueError('Invalid trade list')
    for trade in trades:
        if trade['suit'] not in SUITS:
            raise ValueError('Invalid trade suit')
        integer(trade['price'], 1, 99)
        for role in ('buyer', 'seller'):
            if trade[role] is not None:
                integer(trade[role], high=4)
        validate_time(trade['timeRemainingSeconds'])


class Cancelled(RuntimeError):
    pass


class PythonEngine:
    """Run one Python strategy process; newer states interrupt its computation."""
    def __init__(self, strategy, timeout=10):
        self.timeout = timeout
        self.strategy = pathlib.Path(strategy).resolve()
        self.command = [sys.executable, '-u', '-m', 'figgie_bot.worker',
                        '--strategy', str(self.strategy)]
        self.process = None
        self.active = None
        self.lock = threading.Lock()
        self.sequence = 0
        self.versions = {}
        self.closed = False

    def encode_request(self, state, request_id):
        validate_state(state)
        return (json.dumps({'id': request_id, 'state': state}, allow_nan=False, separators=(',', ':')) + '\n').encode()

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
            raise RuntimeError('Python strategy must return at most 64 actions')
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

    def close(self):
        with self.lock:
            self.closed = True
            process, self.process = self.process, None
            if self.active is not None:
                self.active['cancelled'].set()
                if self.active['process'].poll() is None:
                    self.active['process'].kill()
                # The request thread owns closing its pipes.
                self.active = None
            elif process is not None:
                self.stop_process(process)

    def decide(self, state, client_id='local', version=None):
        # Validate first: malformed input must not interrupt a valid computation.
        data = self.encode_request(state, 0)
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
            if self.active is not None:
                self.active['cancelled'].set()
                if self.active['process'].poll() is None:
                    self.active['process'].kill()
                self.process = None
            elif self.process is not None and self.process.poll() is not None:
                self.stop_process(self.process)
                self.process = None
            if self.process is None:
                self.process = subprocess.Popen(self.command, cwd=pathlib.Path(__file__).resolve().parents[1], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
            self.sequence += 1
            job = {'id': self.sequence, 'process': self.process, 'cancelled': threading.Event()}
            self.active = job
        process = job['process']
        # Replace the validated placeholder request ID without reparsing the state.
        data = self.tag_request(data, job['id'])
        started = time.monotonic()
        success = False
        try:
            remaining_data = memoryview(data)
            response = bytearray()
            deadline = started + self.timeout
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
                            if not chunk or len(response) + len(chunk) > MAX_BODY:
                                raise RuntimeError('Engine exited or exceeded response limit; see terminal diagnostics')
                            response.extend(chunk)
            result = self.decode_response(response, job['id'])
            result['bridgeMs'] = (time.monotonic() - started) * 1000
            with self.lock:
                if job['cancelled'].is_set():
                    raise Cancelled('Computation superseded by a newer state')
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
                    if self.process is process:
                        self.process = None
                self.stop_process(process)



def handler_for(engine):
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
            if self.path != '/decide' or self.headers.get('X-Figgie-Bridge') != '1' or (origin and not origin.startswith('chrome-extension://')):
                self.reply(403, {'error': 'Use the Figgie extension relay'})
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_BODY:
                    raise ValueError('Request body must be 1..65536 bytes')
                self.connection.settimeout(10)
                request = json.loads(self.rfile.read(size))
                print(f"received market state v={request['version']}:\n{json.dumps(request['state'], indent=2)}", flush=True)
                result = engine.decide(request['state'], request['clientId'], request['version'])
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
    parser.add_argument('--strategy', type=pathlib.Path, help='Python file defining decide(state); default: figgie_bot/strategy.py')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--timeout', type=float, default=10, help='hard computation timeout in seconds')
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be positive and finite')
    strategy = args.strategy or pathlib.Path(__file__).with_name('strategy.py')
    if not strategy.is_file():
        parser.error(f'Python strategy file not found: {strategy}')
    engine = PythonEngine(strategy, args.timeout)
    description = f'Python: {strategy.resolve()}'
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
