"""Model transport, strict output parsing, and executable action validation."""
import io
import json
import os
import pickle
import unittest
from unittest.mock import patch

from pydantic import ValidationError
from figgie_bot.models.market import MarketState
from figgie_bot.server import PythonEngine
from strategies.agentic import (Decision, Strategy, request_decision, validated_actions,
                               request_payload, observation)
from test_strategies import state


def decision(kind='take', side='offer', price=3, suit='clubs'):
    return Decision.model_validate_json(json.dumps({'actions': [dict(
        kind=kind, side=side, price=price, suit=suit)]}), strict=True)


class AgenticTests(unittest.TestCase):
    def setUp(self):
        raw = state(cash=3)
        raw['quotes']['clubs']['offer'] = {'seatId': 1, 'price': 3}
        raw['quotes']['clubs']['bid'] = {'seatId': 1, 'price': 2}
        self.state = MarketState.from_wire(raw)

    def test_take_side_semantics_and_budget(self):
        self.assertEqual(len(validated_actions(decision(), self.state)), 1)
        self.assertEqual(len(validated_actions(decision(side='bid', price=2), self.state)), 1)
        self.assertEqual(validated_actions(decision(price=4), self.state), [])
        self.assertEqual(validated_actions(decision(kind='quote', side='bid', price=4), self.state), [])
        self.assertEqual(validated_actions(decision(kind='quote', suit='diamonds'), self.state), [])

    def test_own_quotes_cancel_but_cannot_take(self):
        raw = state()
        raw['quotes']['clubs']['offer'] = {'seatId': 0, 'price': 3}
        own = MarketState.from_wire(raw)
        self.assertEqual(validated_actions(decision(), own), [])
        self.assertEqual(len(validated_actions(decision(kind='cancel', price=None), own)), 1)
        self.assertEqual(validated_actions(decision(kind='cancel', price=None), self.state), [])
        with self.assertRaises(ValueError):
            validated_actions(decision(kind='cancel'), own)
        with self.assertRaises(ValueError):
            validated_actions(decision(price=None), own)

    def test_invalid_outputs(self):
        for price in (True, '3', 0, 100, 3.5):
            with self.subTest(price=price), self.assertRaises(ValidationError):
                decision(price=price)
        with self.assertRaises(ValidationError):
            Decision.model_validate_json('{"actions": [], "code": "anything"}')
        with self.assertRaises(ValidationError):
            Decision.model_validate_json(json.dumps({'actions': [decision().actions[0].model_dump(mode='json')] * 2}))

    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test-key', 'FIGGIE_MODEL': 'test-model'})
    def test_transport_prompt_model_and_checkpoint(self):
        strategy = Strategy()
        strategy.initialize(self.state)
        strategy = pickle.loads(pickle.dumps(strategy))
        response = {'status': 'completed', 'output': [{'type': 'message', 'content': [
            {'type': 'output_text', 'text': decision().model_dump_json()}]}]}
        with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())) as send:
            self.assertEqual(len(strategy.decide(self.state)), 1)
        request = send.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload['model'], 'test-model')
        self.assertFalse(payload['store'])
        self.assertIn('You are a Figgie bot', payload['instructions'])
        current = {name: json.loads(value) for name, value in
                   (line.split(': ', 1) for line in payload['input'][1]['content'].splitlines())}
        self.assertEqual(list(current), ['marketState', 'quotes', 'self'])
        self.assertEqual(current['self']['cash'], 3)
        self.assertNotIn(b'test-key', pickle.dumps(strategy))

    def test_snapshot_changes_preserve_cache_prefix(self):
        initial = observation(self.state)
        raw = state(cash=10)
        raw['timeRemainingSeconds'] = 99
        changed = MarketState.from_wire(raw)
        for model in ('gpt-4.1', 'gpt-5.5', 'gpt-5.6', 'gpt-6.1-sol'):
            with self.subTest(model=model):
                first = request_payload(model, initial, self.state)
                second = request_payload(model, dict(reversed(list(initial.items()))), changed)
                self.assertEqual(first['prompt_cache_key'], second['prompt_cache_key'])
                self.assertEqual(first['instructions'], second['instructions'])
                self.assertEqual(first['text'], second['text'])
                self.assertEqual(first['input'][0], second['input'][0])
                self.assertNotEqual(first['input'][1], second['input'][1])
                if model in ('gpt-5.6', 'gpt-6.1-sol'):
                    self.assertEqual(first['prompt_cache_options']['mode'], 'explicit')
                    self.assertIn('prompt_cache_breakpoint', first['input'][0]['content'][0])
                else:
                    self.assertNotIn('prompt_cache_options', first)
                    self.assertNotIn('prompt_cache_breakpoint', first['input'][0]['content'][0])

    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test-key'})
    def test_cache_usage_reported_without_prompt_or_credentials(self):
        response = {'status': 'completed', 'output': [{'type': 'message', 'content': [
            {'type': 'output_text', 'text': '{"actions":[]}'}]}],
            'usage': {'input_tokens': 1500, 'input_tokens_details': {'cached_tokens': 1152}}}
        with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())), \
                patch('sys.stderr', new_callable=io.StringIO) as log:
            request_decision('test-model', {}, self.state)
        self.assertIn('cached_tokens=1152', log.getvalue())
        self.assertNotIn('test-key', log.getvalue())
        self.assertNotIn('hand', log.getvalue())

    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test-key'})
    def test_incomplete_refused_and_malformed_responses(self):
        for response in ({'status': 'incomplete'}, {'status': 'completed', 'output': []},
                         {'status': 'completed', 'output': [{'type': 'message', 'content': [{'type': 'refusal'}]}]}):
            with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())):
                with self.assertRaises(ValueError):
                    request_decision('test-model', {}, self.state)

    def test_model_forwarded_to_worker(self):
        engine = PythonEngine('strategies/agentic.py', model='selected-model')
        self.assertEqual(engine.command[-2:], ['--model', 'selected-model'])
        engine.close()

class LocalAgenticTests(unittest.TestCase):
    def test_local_transport_and_validation(self):
        from strategies.agentic import request_local_decision, observation
        typed = MarketState.from_wire(state())
        response = {'choices': [{'finish_reason': 'stop', 'message': {
            'content': decision(kind='quote').model_dump_json()}}]}
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'must-not-be-sent'}), \
                patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())) as send:
            result = request_local_decision('http://127.0.0.1:8080/v1/', 'figgie-qwen', observation(typed), typed)
        self.assertEqual(len(validated_actions(result, typed)), 1)
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, 'http://127.0.0.1:8080/v1/chat/completions')
        self.assertIsNone(request.get_header('Authorization'))
        payload = json.loads(request.data)
        self.assertTrue(payload['cache_prompt'])
        self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])
        self.assertEqual(payload['response_format']['type'], 'json_schema')
        self.assertEqual(payload['model'], 'figgie-qwen')

    def test_local_bad_responses(self):
        from strategies.agentic import request_local_decision
        typed = MarketState.from_wire(state())
        responses = [{}, {'choices': []}, {'choices': [{'finish_reason': 'length'}]},
                     {'choices': [{'finish_reason': 'stop', 'message': {'content': 'not JSON'}}]},
                     {'choices': [{'finish_reason': 'stop', 'message': {'tool_calls': [{}]}}]}]
        for response in responses:
            with self.subTest(response=response), \
                    patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())):
                with self.assertRaises(ValueError):
                    request_local_decision('http://localhost:8080/v1', 'local', {}, typed)

    def test_local_prefix_stays_stable_and_strategy_selects_local(self):
        from strategies.agentic import local_payload, observation
        typed = MarketState.from_wire(state())
        changed = MarketState.from_wire(state(cash=20))
        first = local_payload('local', observation(typed), typed)
        second = local_payload('local', observation(typed), changed)
        self.assertEqual(first['messages'][:2], second['messages'][:2])
        self.assertNotEqual(first['messages'][2], second['messages'][2])
        with patch.dict(os.environ, {'FIGGIE_MODEL': 'local', 'FIGGIE_BASE_URL': 'http://localhost:8080/v1'}), \
                patch('strategies.agentic.request_local_decision', return_value=Decision(actions=[])) as local, \
                patch('strategies.agentic.request_decision') as hosted:
            strategy = Strategy()
            strategy.initialize(typed)
            strategy = pickle.loads(pickle.dumps(strategy))
            self.assertEqual(strategy.decide(typed), [])
            local.assert_called_once()
            hosted.assert_not_called()
        engine = PythonEngine('strategies/agentic.py', model='local', base_url='http://localhost:8080/v1')
        self.assertEqual(engine.command[-2:], ['--base-url', 'http://localhost:8080/v1'])
        engine.close()
