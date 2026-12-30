#!/usr/bin/env python3
"""Persistent strategy subprocess; JSON lines are private transport, not user code."""
import argparse
import base64
import contextlib
import importlib.util
import inspect
import json
import os
import pathlib
import pickle
import sys
import time
import traceback
from typing import cast

from figgie_bot.models.market import MarketState
from figgie_bot.models.strategy import BaseStrategy
from figgie_bot.models.wire import actions_to_wire


def load_strategy(path: pathlib.Path) -> type[BaseStrategy]:
    sys.path.insert(0, str(path.parent))
    strategy_dir = pathlib.Path(__file__).resolve().parents[1] / 'strategies'
    name = f'strategies.{path.stem}' if path.parent == strategy_dir and path.stem.isidentifier() else 'figgie_strategy'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # Strategy prints (including import-time prints) must not corrupt the pipe.
    with contextlib.redirect_stdout(sys.stderr):
        spec.loader.exec_module(module)
    strategy_class = getattr(module, 'Strategy', None)
    if not isinstance(strategy_class, type) or not issubclass(strategy_class, BaseStrategy):
        raise TypeError('Strategy file must define a Strategy class inheriting from BaseStrategy')
    if inspect.isabstract(strategy_class):
        missing = ', '.join(sorted(strategy_class.__abstractmethods__))
        raise TypeError(f'Strategy must implement abstract methods: {missing}')
    return cast(type[BaseStrategy], strategy_class)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strategy', type=pathlib.Path, required=True)
    parser.add_argument('--model')
    parser.add_argument('--base-url')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    os.environ['FIGGIE_DEVICE'] = args.device
    if args.model:
        os.environ['FIGGIE_MODEL'] = args.model
    if args.base_url:
        os.environ['FIGGIE_BASE_URL'] = args.base_url
    else:
        os.environ.pop('FIGGIE_BASE_URL', None)
    strategy_class = load_strategy(args.strategy.resolve())
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request['id']
            state = MarketState.from_wire(request['state'])
            started = time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                checkpoint = request.get('checkpoint')
                strategy = (pickle.loads(base64.b64decode(checkpoint, validate=True))
                            if checkpoint is not None else strategy_class())
                if request.get('phase') == 'initialize':
                    initialized = strategy.initialize(state)
                    if initialized is not None:
                        if inspect.iscoroutine(initialized):
                            initialized.close()
                        raise TypeError('initialize(initial_state) must be synchronous and return None')
                    actions = []
                else:
                    actions = strategy.decide(state)
            wire_actions = actions_to_wire(actions)
            with contextlib.redirect_stdout(sys.stderr):
                checkpoint = base64.b64encode(pickle.dumps(strategy, protocol=pickle.HIGHEST_PROTOCOL)).decode('ascii')
            compute_ms = (time.perf_counter() - started) * 1000
            output = json.dumps({'id': request_id, 'actions': wire_actions, 'computeMs': compute_ms,
                                 'checkpoint': checkpoint}, allow_nan=False)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            output = json.dumps({'id': request_id, 'error': f'{type(error).__name__}: {error}'})
        print(output, flush=True)


if __name__ == '__main__':
    main()
