#!/usr/bin/env python3
"""Persistent strategy subprocess; JSON lines are private transport, not user code."""
import argparse
import contextlib
import importlib.util
import json
import pathlib
import sys
import time
import traceback
from typing import cast

from figgie_bot.models import MarketState, Strategy, actions_to_wire


def load_strategy(path: pathlib.Path) -> Strategy:
    sys.path.insert(0, str(path.parent))
    strategy_dir = pathlib.Path(__file__).resolve().parents[1] / 'strategies'
    name = f'strategies.{path.stem}' if path.parent == strategy_dir and path.stem.isidentifier() else 'figgie_strategy'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # Strategy prints (including import-time prints) must not corrupt the pipe.
    with contextlib.redirect_stdout(sys.stderr):
        spec.loader.exec_module(module)
    if not callable(getattr(module, 'decide', None)):
        raise TypeError('Strategy must define decide(state)')
    return cast(Strategy, module.decide)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strategy', type=pathlib.Path, required=True)
    args = parser.parse_args()
    decide = load_strategy(args.strategy.resolve())
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request['id']
            state = MarketState.from_wire(request['state'])
            started = time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                actions = decide(state)
            compute_ms = (time.perf_counter() - started) * 1000
            wire_actions = actions_to_wire(actions)
            output = json.dumps({'id': request_id, 'actions': wire_actions, 'computeMs': compute_ms}, allow_nan=False)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            output = json.dumps({'id': request_id, 'error': f'{type(error).__name__}: {error}'})
        print(output, flush=True)


if __name__ == '__main__':
    main()
