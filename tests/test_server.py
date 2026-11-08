#!/usr/bin/env python3
"""Test the real Python strategy subprocess without opening sockets."""
import io
import json
import pathlib
import tempfile
import threading
import time
import types
import contextlib
import unittest
from figgie_bot.server import PythonEngine, Cancelled, handler_for

ROOT = pathlib.Path(__file__).resolve().parents[1]


def state():
    return {'schemaVersion': 1, 'self': {'seatId': 0, 'cash': 350, 'hand': dict(zip(('spades','clubs','diamonds','hearts'), (4,3,1,2)))},
            'quotes': {s: {'bid': None, 'offer': {'seatId': 1, 'price': 10} if s == 'hearts' else None,
                          'lastPrice': 7 if s == 'hearts' else None} for s in ('spades','clubs','diamonds','hearts')},
            'timeRemainingSeconds': 100, 'recentTrades': [{'suit':'hearts','price':7,'buyer':0,'seller':1,'timeRemainingSeconds':101}]}


class PythonTests(unittest.TestCase):
    def setUp(self):
        self.engine = PythonEngine(ROOT/'tests/fixtures/strategy.py')

    def tearDown(self):
        self.engine.close()

    def test_roundtrip_prints_do_not_corrupt_protocol_and_idle_worker_reused(self):
        result = self.engine.decide(state())
        self.assertEqual(result['actions'], [{'kind':'take','suit':'hearts','side':'offer','price':10}])
        process = self.engine.process
        self.engine.decide(state())
        self.assertIs(process,self.engine.process)
        self.assertGreaterEqual(result['computeMs'],0)

    def test_strategy_state_persists_and_resets_for_each_game(self):
        with tempfile.TemporaryDirectory() as directory:
            strategy = pathlib.Path(directory) / 'strategy.py'
            strategy.write_text(
                'from figgie_bot.models.actions import QuoteAction\nfrom figgie_bot.models.common import Suit, Side\n'
                'from figgie_bot.models.strategy import BaseStrategy\n'
                'class Strategy(BaseStrategy):\n'
                '    def initialize(self, initial_state): pass\n'
                '    def __init__(self):\n'
                '        print("constructor diagnostics")\n'
                '        self.calls = 0\n'
                '    def decide(self, state):\n'
                '        self.calls += 1\n'
                '        return [QuoteAction(suit=Suit.HEARTS, side=Side.BID, price=self.calls)]\n'
            )
            engine = PythonEngine(strategy)
            raw = state()
            raw.update(matchId='match-a', round=1)
            def price(client='tab'):
                return engine.decide(raw, client)['actions'][0]['price']
            try:
                self.assertEqual(price(), 1)
                process = engine.process
                self.assertEqual(price(), 2)
                raw['round'] = 2
                self.assertEqual(price(), 1)
                self.assertEqual(price(), 2)
                raw['matchId'] = 'match-b'
                self.assertEqual(price(), 1)
                self.assertEqual(price('another-tab'), 1)
                self.assertIs(engine.process, process)
            finally:
                engine.close()

    def test_single_action_variants(self):
        for cash, expected in [
            (994, {'kind':'quote','suit':'clubs','side':'bid','price':4}),
            (993, {'kind':'cancel','suit':'diamonds','side':'offer'}),
            (992, {'kind':'take','suit':'spades','side':'bid','price':8}),
        ]:
            with self.subTest(cash=cash):
                raw = state(); raw['self']['cash'] = cash
                self.assertEqual(self.engine.decide(raw)['actions'], [expected])

    def test_worker_returns_multiple_actions(self):
        reply = {'id':1,'computeMs':1,'actions':[
            {'kind':'cancel','suit':'hearts','side':'bid'},
            {'kind':'cancel','suit':'clubs','side':'bid'},
        ]}
        self.assertEqual(self.engine.decode_response(json.dumps(reply),1)['actions'],reply['actions'])
        raw = state(); raw['self']['cash'] = 991
        self.assertEqual(self.engine.decide(raw)['actions'], [
            {'kind':'quote','suit':'clubs','side':'bid','price':4},
            {'kind':'cancel','suit':'diamonds','side':'offer'},
        ])

    def test_default_observer(self):
        engine = PythonEngine(ROOT/'strategies/observe.py')
        try: self.assertEqual(engine.decide(state())['actions'],[])
        finally: engine.close()

    def test_newer_state_cancels_running_python(self):
        slow = state(); slow['self']['cash'] = 999
        failures = []
        def compute():
            try: self.engine.decide(slow,'tab',1)
            except Exception as error: failures.append(error)
        thread = threading.Thread(target=compute)
        thread.start()
        deadline=time.monotonic()+2
        while self.engine.active is None and time.monotonic()<deadline:
            time.sleep(0.001)
        self.assertIsNotNone(self.engine.active)
        old=self.engine.active['process']
        self.assertEqual(len(self.engine.decide(state(),'tab',2)['actions']),1)
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(failures),1)
        self.assertIsInstance(failures[0],Cancelled)
        self.assertIsNotNone(old.poll())
        self.assertIsNot(old,self.engine.process)
        with self.assertRaises(Cancelled): self.engine.decide(state(),'tab',1)

    def test_cancelled_and_failed_decisions_roll_back_instance_state(self):
        with tempfile.TemporaryDirectory() as directory:
            started = pathlib.Path(directory) / 'started'
            strategy = pathlib.Path(directory) / 'strategy.py'
            strategy.write_text(
                'import pathlib\n'
                'from figgie_bot.models.actions import QuoteAction\nfrom figgie_bot.models.common import Suit, Side\n'
                'from figgie_bot.models.strategy import BaseStrategy\n'
                'class Strategy(BaseStrategy):\n'
                '    def initialize(self, initial_state): pass\n'
                '    def __init__(self): self.history = []\n'
                '    def decide(self, state):\n'
                '        self.history.append(state.self.cash)\n'
                '        if state.self.cash == 999:\n'
                f'            pathlib.Path({str(started)!r}).touch()\n'
                '            while True: pass\n'
                '        if state.self.cash == 998: raise ValueError("failed decision")\n'
                '        if state.self.cash == 997: return None\n'
                '        if state.self.cash == 996: self.unpicklable = lambda: None\n'
                '        return [QuoteAction(suit=Suit.HEARTS, side=Side.BID, price=len(self.history))]\n'
            )
            engine = PythonEngine(strategy)
            failures = []
            def compute(raw):
                try: engine.decide(raw, 'tab', 2)
                except Exception as error: failures.append(error)
            thread = None
            try:
                self.assertEqual(engine.decide(state(), 'tab', 1)['actions'][0]['price'], 1)
                old = engine.process
                slow = state(); slow['self']['cash'] = 999
                thread = threading.Thread(target=compute, args=(slow,))
                thread.start()
                deadline = time.monotonic() + 2
                while not started.exists() and time.monotonic() < deadline: time.sleep(0.001)
                self.assertTrue(started.exists())
                # This must complete without releasing the CPU-bound decision.
                engine.timeout = 2
                self.assertEqual(engine.decide(state(), 'tab', 3)['actions'][0]['price'], 2)
                thread.join(2)
                self.assertFalse(thread.is_alive())
                self.assertEqual(len(failures), 1)
                self.assertIsInstance(failures[0], Cancelled)
                self.assertIsNotNone(old.poll())
                self.assertIsNot(engine.process, old)
                for cash, expected in ((998, 3), (997, 4), (996, 5)):
                    raw = state(); raw['self']['cash'] = cash
                    with self.assertRaises(RuntimeError): engine.decide(raw, 'tab')
                    self.assertEqual(engine.decide(state(), 'tab')['actions'][0]['price'], expected)
                # Timeout also restores the last committed nested history.
                engine.timeout = 0.1
                with self.assertRaises(TimeoutError): engine.decide(slow, 'tab')
                engine.timeout = 2
                self.assertEqual(engine.decide(state(), 'tab')['actions'][0]['price'], 6)
                new_game = state(); new_game.update(matchId='next', round=1)
                self.assertEqual(engine.decide(new_game, 'tab')['actions'][0]['price'], 1)
            finally:
                engine.close()
                if thread is not None: thread.join(2)

    def test_superseded_complete_response_cannot_commit_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            strategy = pathlib.Path(directory) / 'strategy.py'
            strategy.write_text(
                'from figgie_bot.models.actions import QuoteAction\nfrom figgie_bot.models.common import Suit, Side\n'
                'from figgie_bot.models.strategy import BaseStrategy\n'
                'class Strategy(BaseStrategy):\n'
                '    def initialize(self, initial_state): pass\n'
                '    def __init__(self): self.calls = 0\n'
                '    def decide(self, state):\n'
                '        self.calls += 1\n'
                '        return [QuoteAction(suit=Suit.HEARTS, side=Side.BID, price=self.calls)]\n'
            )
            engine = PythonEngine(strategy)
            decoded, release = threading.Event(), threading.Event()
            original_decode = engine.decode_response
            failures = []
            def decode(line, request_id):
                result = original_decode(line, request_id)
                if request_id == 2:
                    decoded.set()
                    if not release.wait(3): raise TimeoutError('test did not release response')
                return result
            engine.decode_response = decode
            def compute():
                try: engine.decide(state(), 'tab', 2)
                except Exception as error: failures.append(error)
            thread = None
            try:
                self.assertEqual(engine.decide(state(), 'tab', 1)['actions'][0]['price'], 1)
                thread = threading.Thread(target=compute)
                thread.start()
                self.assertTrue(decoded.wait(2))
                self.assertEqual(engine.decide(state(), 'tab', 3)['actions'][0]['price'], 2)
                release.set()
                thread.join(2)
                self.assertFalse(thread.is_alive())
                self.assertEqual(len(failures), 1)
                self.assertIsInstance(failures[0], Cancelled)
                self.assertEqual(engine.decide(state(), 'tab', 4)['actions'][0]['price'], 3)
            finally:
                release.set()
                engine.close()
                if thread is not None: thread.join(2)

    def test_initialization_survives_updates_and_seeds_latest_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            started = pathlib.Path(directory) / 'started'
            release = pathlib.Path(directory) / 'release'
            log = pathlib.Path(directory) / 'initializations'
            strategy = pathlib.Path(directory) / 'strategy.py'
            strategy.write_text(
                'import pathlib, time\n'
                'from figgie_bot.models.actions import QuoteAction\nfrom figgie_bot.models.common import Suit, Side\n'
                'from figgie_bot.models.strategy import BaseStrategy\n'
                'class Strategy(BaseStrategy):\n'
                '    def __init__(self): self.calls = 0\n'
                '    def initialize(self, state):\n'
                f'        with open({str(log)!r}, "a") as f: f.write("init\\n")\n'
                '        self.first_cash = state.self.cash\n'
                '        self.initial_state = state\n'
                f'        pathlib.Path({str(started)!r}).touch()\n'
                f'        while not pathlib.Path({str(release)!r}).exists(): time.sleep(0.001)\n'
                '    def decide(self, state):\n'
                '        self.calls += 1\n'
                '        assert self.initial_state.self.cash == self.first_cash\n'
                '        if state.self.cash == 999:\n'
                f'            pathlib.Path({str(started)!r} + "-decision").touch()\n'
                '            while True: pass\n'
                '        return [QuoteAction(suit=Suit.HEARTS, side=Side.BID, price=self.first_cash),\n'
                '                QuoteAction(suit=Suit.CLUBS, side=Side.BID, price=state.self.cash),\n'
                '                QuoteAction(suit=Suit.SPADES, side=Side.BID, price=self.calls)]\n'
            )
            engine = PythonEngine(strategy, init_timeout=2)
            failures = []
            threads = []
            def compute(raw, version):
                try: engine.decide(raw, 'tab', version)
                except Exception as error: failures.append(error)
            raw = state(); raw['self']['cash'] = 7
            try:
                # The original waiting HTTP/request owner can disappear without
                # owning or cancelling initialization.
                threads.append(threading.Thread(target=compute, args=(raw, 1)))
                threads[-1].start()
                deadline = time.monotonic() + 2
                while not started.exists() and time.monotonic() < deadline: time.sleep(0.001)
                self.assertTrue(started.exists())
                init_process = engine.initializing['process']
                latest = state(); latest['self']['cash'] = 8
                for version in (2, 3):
                    result = engine.decide(latest, 'tab', version, wait_for_initialization=False)
                    self.assertTrue(result['initializing'])
                    self.assertEqual(result['actions'], [])
                    self.assertIs(engine.initializing['process'], init_process)
                    self.assertIsNone(engine.active)
                threads[0].join(1)
                self.assertFalse(threads[0].is_alive())
                self.assertIsInstance(failures[0], Cancelled)
                release.touch()
                latest['self']['cash'] = 9
                result = engine.decide(latest, 'tab', 4)
                self.assertEqual([a['price'] for a in result['actions']], [7, 9, 1])
                self.assertEqual(log.read_text(), 'init\n')
                # Cancelling a real decision must restore the initialized prior.
                slow = state(); slow['self']['cash'] = 999
                threads.append(threading.Thread(target=compute, args=(slow, 5)))
                threads[-1].start()
                decision_started = pathlib.Path(str(started) + '-decision')
                deadline = time.monotonic() + 2
                while not decision_started.exists() and time.monotonic() < deadline: time.sleep(0.001)
                self.assertTrue(decision_started.exists())
                result = engine.decide(latest, 'tab', 6)
                self.assertEqual([a['price'] for a in result['actions']], [7, 9, 2])
                self.assertEqual(log.read_text(), 'init\n')
                threads[-1].join(2)
                self.assertFalse(threads[-1].is_alive())
                self.assertEqual(len(failures), 2)
                latest.update(matchId='new-match', round=1)
                result = engine.decide(latest, 'tab', 7)
                self.assertEqual([a['price'] for a in result['actions']], [9, 9, 1])
                self.assertEqual(log.read_text(), 'init\ninit\n')
            finally:
                release.touch()
                engine.close()
                for thread in threads: thread.join(2)

    def test_initialization_failure_timeout_and_game_change(self):
        with tempfile.TemporaryDirectory() as directory:
            started = pathlib.Path(directory) / 'started'
            strategy = pathlib.Path(directory) / 'strategy.py'
            strategy.write_text(
                'import pathlib\n'
                'from figgie_bot.models.strategy import BaseStrategy\n'
                'class Strategy(BaseStrategy):\n'
                '    def initialize(self, state):\n'
                '        if state.self.cash == 998: raise ValueError("init failed")\n'
                '        if state.self.cash == 997: return []\n'
                '        if state.self.cash == 999:\n'
                f'            pathlib.Path({str(started)!r}).touch()\n'
                '            while True: pass\n'
                '        self.ready = True\n'
                '    def decide(self, state):\n'
                '        assert self.ready\n'
                '        return []\n'
            )
            engine = PythonEngine(strategy, init_timeout=0.3)
            try:
                raw = state(); raw['self']['cash'] = 998
                with self.assertRaisesRegex(RuntimeError, 'init failed'): engine.decide(raw)
                self.assertIsNone(engine.checkpoint)
                # Asynchronous HTTP polling must also surface setup failures,
                # rather than silently starting initialization again forever.
                self.assertTrue(engine.decide(raw, wait_for_initialization=False)['initializing'])
                failed_job = engine.initializing
                if failed_job is not None:
                    self.assertTrue(failed_job['done'].wait(2))
                with self.assertRaisesRegex(RuntimeError, 'init failed'):
                    engine.decide(raw, wait_for_initialization=False)
                raw['self']['cash'] = 997
                with self.assertRaisesRegex(RuntimeError, 'synchronous and return None'):
                    engine.decide(raw)
                raw['self']['cash'] = 999
                with self.assertRaises(TimeoutError): engine.decide(raw)
                self.assertIsNone(engine.checkpoint)
                self.assertEqual(engine.decide(state())['actions'], [])
                # A different game may replace obsolete initialization.
                engine.init_timeout = 2
                raw.update(matchId='old', round=1)
                result = engine.decide(raw, wait_for_initialization=False)
                self.assertTrue(result['initializing'])
                old = engine.initializing['process']
                new = state(); new.update(matchId='new', round=1)
                self.assertEqual(engine.decide(new)['actions'], [])
                self.assertIsNotNone(old.poll())
                self.assertEqual(engine.checkpoint_game, ('local', 'new', 1))
                # Closing the server also interrupts initialization.
                raw.update(matchId='another', round=1)
                self.assertTrue(engine.decide(raw, wait_for_initialization=False)['initializing'])
                job = engine.initializing
                engine.close()
                self.assertTrue(job['done'].wait(2))
                self.assertIsNotNone(job['process'].poll())
            finally:
                engine.close()

    def test_errors_and_invalid_actions_stop_worker(self):
        for cash, error_type in ((998,RuntimeError),(997,RuntimeError),(996,RuntimeError),(995,RuntimeError)):
            s=state();s['self']['cash']=cash
            with self.assertRaises(error_type): self.engine.decide(s)
            self.assertIsNone(self.engine.process)
        self.assertEqual(len(self.engine.decide(state())['actions']),1)

    def test_timeout_and_restart(self):
        s=state();s['self']['cash']=999;self.engine.timeout=0.1
        with self.assertRaises(TimeoutError): self.engine.decide(s)
        self.assertIsNone(self.engine.process)
        self.engine.timeout=10
        self.assertEqual(len(self.engine.decide(state())['actions']),1)

    def test_import_timeout_also_covers_input_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            strategy=pathlib.Path(directory)/'strategy.py'
            strategy.write_text('import time\ntime.sleep(2)\nfrom figgie_bot.models.strategy import BaseStrategy\nclass Strategy(BaseStrategy):\n    def initialize(self, state): pass\n    def decide(self, state): return []\n')
            engine=PythonEngine(strategy,timeout=0.1,init_timeout=0.1)
            s=state();s['padding']='x'*40000
            started=time.monotonic()
            try:
                with self.assertRaises(TimeoutError): engine.decide(s)
                self.assertLess(time.monotonic()-started,1.5)
                self.assertIsNone(engine.process)
            finally: engine.close()

    def test_http_envelope_matches_existing_browser_contract(self):
        self.engine.decide(state(), 'test-http', 1)  # Initialization is tested separately.
        handler=handler_for(self.engine).__new__(handler_for(self.engine))
        body=json.dumps({'clientId':'test-http','version':2,'state':state()}).encode()
        handler.path='/decide'
        handler.headers={'Content-Length':str(len(body)),'X-Figgie-Bridge':'1','Origin':'chrome-extension://test'}
        handler.connection=types.SimpleNamespace(settimeout=lambda _:None)
        handler.rfile,handler.wfile=io.BytesIO(body),io.BytesIO()
        statuses=[]
        handler.send_response=statuses.append
        handler.send_header=lambda *_:None
        handler.end_headers=lambda:None
        output = io.StringIO()
        with contextlib.redirect_stdout(output): handler.do_POST()
        received, decision = output.getvalue().split('\ndecision:', 1)
        heading, logged_state = received.split('\n', 1)
        self.assertEqual(heading, 'received market state v=2:')
        self.assertEqual(json.loads(logged_state), state())
        self.assertIn('action(s)', decision)
        self.assertEqual(statuses,[200])
        response=json.loads(handler.wfile.getvalue())
        self.assertEqual(len(response['actions']),1)
        self.assertIn('computeMs',response)
        self.assertIn('bridgeMs',response)


if __name__ == '__main__': unittest.main(verbosity=2)
