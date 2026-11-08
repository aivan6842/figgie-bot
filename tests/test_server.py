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
                'from figgie_bot.models import QuoteAction, Suit, Side\n'
                'class Strategy:\n'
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
            strategy.write_text('import time\ntime.sleep(2)\nclass Strategy:\n    def decide(self, state): return []\n')
            engine=PythonEngine(strategy,timeout=0.1)
            s=state();s['padding']='x'*40000
            started=time.monotonic()
            try:
                with self.assertRaises(TimeoutError): engine.decide(s)
                self.assertLess(time.monotonic()-started,1.5)
                self.assertIsNone(engine.process)
            finally: engine.close()

    def test_http_envelope_matches_existing_browser_contract(self):
        handler=handler_for(self.engine).__new__(handler_for(self.engine))
        body=json.dumps({'clientId':'test-http','version':1,'state':state()}).encode()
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
        self.assertEqual(heading, 'received market state v=1:')
        self.assertEqual(json.loads(logged_state), state())
        self.assertIn('action(s)', decision)
        self.assertEqual(statuses,[200])
        response=json.loads(handler.wfile.getvalue())
        self.assertEqual(len(response['actions']),1)
        self.assertIn('computeMs',response)
        self.assertIn('bridgeMs',response)


if __name__ == '__main__': unittest.main(verbosity=2)
