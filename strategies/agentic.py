"""Structured decisions through OpenAI Responses or local llama.cpp chat."""
import json
import hashlib
import os
import re
import sys
import urllib.error
import urllib.request
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from figgie_bot.models.actions import CancelAction, QuoteAction, TakeAction
from figgie_bot.models.common import Side, Suit
from figgie_bot.models.strategy import BaseStrategy

# Rules source: https://www.figgie.com/how-to-play
SYSTEM_PROMPT = """You are a Figgie bot. Decide what to do to maximize your expected
final cash, including settlement, over rounds of Figgie.

Rules: 4 or 5 players share a randomly dealt 40-card deck evenly. Suit totals
are 12, 10, 10, and 8 in an unknown random assignment. Spades/clubs are black;
hearts/diamonds are red. The goal suit is the OTHER suit of the same color as
the 12-card suit, so it has 8 or 10 cards. Players ante equal shares of a
200-chip pot. At settlement each goal card pays 10 chips; the remaining pot
(200 minus 10 times the total goal cards) goes to whoever holds the most goal
cards, split equally among tied leaders. Other suits pay zero. Trading is
simultaneous until the round ends. Each trade exchanges one card for chips.
After a trade all quotes in all suits are cleared. Infer the hidden goal from
your hand and public trading, but do not assume opponents know it.

You will receive public market state (seats, trade count, recent trades newest
first, and remaining seconds), followed by current quotes and finally your own
seat, hand and cash. Missing fields are unknown; recent trades are only a
window of at most 30, not necessarily the whole round. The initial observation
is provided separately and may be mid-round. Use the supplied timer rather than
assuming a round duration. You cannot see other players' hands.

Choose zero or one action for this snapshot. An empty actions list means wait.
quote: post a bid to buy or an offer to sell one card at your chosen price.
take: accept the displayed side at exactly its displayed price; taking an
OFFER BUYS a card, taking a BID SELLS a card. Never take your own quote.
cancel: remove your own quote on that suit and side; price must be null.
For quote/take, price must be an integer from 1 to 99. Buy only with current
cash and sell only cards in your current hand. Do not assume pending fills.
Actions are intentions, not confirmed executions. New market updates discard
obsolete decisions; the next snapshot is authoritative. Return only the
structured actions object. No tools, prose, or extra fields are needed.
"""


class DecisionAction(BaseModel):
    model_config = ConfigDict(extra='forbid')
    kind: Literal['quote', 'take', 'cancel']
    suit: Suit
    side: Side
    price: int | None = Field(ge=1, le=99)


class Decision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    actions: list[DecisionAction] = Field(max_length=1)


def stable_json(value):
    """Canonical nested mappings without changing semantically ordered arrays."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


DECISION_FORMAT = {'type': 'json_schema', 'name': 'figgie_decision',
                   'strict': True, 'schema': Decision.model_json_schema()}
# Independent of snapshots, game IDs, credentials, and worker restarts.
CACHE_KEY = 'figgie-' + hashlib.sha256(
    (SYSTEM_PROMPT + stable_json(DECISION_FORMAT)).encode()).hexdigest()[:32]


def observation(state):
    data = state.model_dump(mode='json', by_alias=True)
    player = data.pop('self')
    quotes = data.pop('quotes')
    return {'marketState': data, 'quotes': quotes, 'self': player}


def request_payload(model, initial_state, state):
    # Preserve section order, but canonicalize mappings within each section.
    current = observation(state)
    content = '\n'.join(f'{name}: {stable_json(value)}' for name, value in current.items())
    initial = {'role': 'user', 'content': [
        {'type': 'input_text', 'text': 'initialObservation: ' + stable_json(initial_state)}]}
    payload = {
        'model': model, 'store': False, 'prompt_cache_key': CACHE_KEY,
        'instructions': SYSTEM_PROMPT,
        'input': [initial, {'role': 'user', 'content': content}],
        'text': {'format': DECISION_FORMAT},
    }
    # GPT-5.6+ supports explicit breakpoints. Cache the stable round prefix,
    # avoiding cache writes for the changing snapshot. Other models retain
    # automatic caching and their model/organization-specific retention defaults.
    version = re.match(r'^gpt-(\d+)(?:\.(\d+))?(?:-|$)', model)
    if version and (int(version[1]), int(version[2] or 0)) >= (5, 6):
        payload['prompt_cache_options'] = {'mode': 'explicit', 'ttl': '30m'}
        initial['content'][0]['prompt_cache_breakpoint'] = {'mode': 'explicit'}
    return payload


def request_decision(model, initial_state, state):
    key = os.environ.get('OPENAI_API_KEY', '').strip()
    if not key:
        raise ValueError('OPENAI_API_KEY is required')
    payload = request_payload(model, initial_state, state)
    request = urllib.request.Request(
        'https://api.openai.com/v1/responses', data=json.dumps(payload).encode(),
        headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'},
        method='POST')
    try:
        with urllib.request.urlopen(request, timeout=9) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        # Do not include response bodies or credentials in worker diagnostics.
        raise RuntimeError(f'OpenAI request failed (HTTP {error.code})') from None
    usage = result.get('usage') or {}
    details = usage.get('input_tokens_details') or {}
    print(f"OpenAI usage: input_tokens={usage.get('input_tokens', 'unknown')} "
          f"cached_tokens={details.get('cached_tokens', 'unknown')} "
          f"cache_write_tokens={details.get('cache_write_tokens', 'unknown')}",
          file=sys.stderr, flush=True)
    if result.get('status') != 'completed':
        raise ValueError('Model response did not complete')
    parts = [part for item in result.get('output', []) if item.get('type') == 'message'
             for part in item.get('content', [])]
    if any(part.get('type') == 'refusal' for part in parts):
        raise ValueError('Model refused the decision')
    text = ''.join(part['text'] for part in parts if part.get('type') == 'output_text')
    return Decision.model_validate_json(text, strict=True)


def local_payload(model, initial_state, state):
    current = observation(state)
    return {
        'model': model,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': 'initialObservation: ' + stable_json(initial_state)},
            {'role': 'user', 'content': '\n'.join(
                f'{name}: {stable_json(value)}' for name, value in current.items())},
        ],
        'stream': False, 'temperature': 0, 'max_tokens': 256,
        'cache_prompt': True,
        'chat_template_kwargs': {'enable_thinking': False},
        'response_format': {'type': 'json_schema', 'json_schema': {
            'name': 'figgie_decision', 'strict': True, 'schema': Decision.model_json_schema()}},
    }


def request_local_decision(base_url, model, initial_state, state):
    request = urllib.request.Request(
        base_url.rstrip('/') + '/chat/completions',
        data=json.dumps(local_payload(model, initial_state, state)).encode(),
        headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(request, timeout=9) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f'llama.cpp request failed (HTTP {error.code})') from None
    except urllib.error.URLError as error:
        raise RuntimeError(f'Cannot reach llama.cpp at {base_url}: {error.reason}') from None
    choices = result.get('choices')
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError('llama.cpp response must contain one choice')
    choice = choices[0]
    if choice.get('finish_reason') != 'stop':
        raise ValueError('llama.cpp decision did not complete (possibly output limit)')
    message = choice.get('message') or {}
    if message.get('refusal') or message.get('tool_calls'):
        raise ValueError('llama.cpp did not return a decision')
    content = message.get('content')
    if not isinstance(content, str):
        raise ValueError('llama.cpp decision content is missing')
    print(f"llama.cpp usage: {json.dumps(result.get('usage', {}))}; "
          f"timings: {json.dumps(result.get('timings', {}))}", file=sys.stderr, flush=True)
    return Decision.model_validate_json(content, strict=True)


def validated_actions(decision, state):
    actions = []
    for action in decision.actions:
        market = state.quotes[action.suit]
        quote = getattr(market, action.side.value)
        if action.kind == 'cancel':
            if action.price is not None:
                raise ValueError('Cancellation price must be null')
            if quote is not None and quote.seat_id == state.self.seat_id:
                actions.append(CancelAction(suit=action.suit, side=action.side))
            continue
        if action.price is None:
            raise ValueError('Trading action requires a price')
        if action.kind == 'take' and (quote is None or quote.seat_id == state.self.seat_id
                                     or quote.price != action.price):
            continue
        buying = action.side is (Side.OFFER if action.kind == 'take' else Side.BID)
        if buying and state.self.cash < action.price:
            continue
        if not buying and state.self.hand[action.suit] < 1:
            continue
        cls = TakeAction if action.kind == 'take' else QuoteAction
        actions.append(cls(suit=action.suit, side=action.side, price=action.price))
    return actions


class Strategy(BaseStrategy):
    def initialize(self, initial_state):
        self.model = os.environ.get('FIGGIE_MODEL', '').strip()
        if not self.model:
            raise ValueError('Launch the server with --model MODEL_ID')
        self.initial_state = observation(initial_state)
        self.base_url = os.environ.get('FIGGIE_BASE_URL')

    def decide(self, state):
        if state.time_remaining_seconds == 0:
            return []
        if self.base_url:
            decision = request_local_decision(self.base_url, self.model, self.initial_state, state)
        else:
            decision = request_decision(self.model, self.initial_state, state)
        return validated_actions(decision, state)
