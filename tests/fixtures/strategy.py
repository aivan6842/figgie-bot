"""Test-only strategy. Exercises the real Python worker transport."""
import time
from figgie_bot import __doc__ as package_description

assert package_description

print('fixture import diagnostics')


def decide(state):
    print('fixture decision diagnostics')
    if state['self']['cash'] == 999:
        time.sleep(1)
    if state['self']['cash'] == 998:
        raise ValueError('fixture strategy error')
    if state['self']['cash'] == 997:
        return [{'kind': 'quote', 'suit': 'hearts', 'side': 'bid', 'price': 100}]
    if state['self']['cash'] == 996:
        return None
    assert state['self']['hand'] == {'spades': 4, 'clubs': 3, 'diamonds': 1, 'hearts': 2}
    assert state['quotes']['hearts']['offer'] == {'seatId': 1, 'price': 10}
    assert state['quotes']['spades']['bid'] is None
    assert state['recentTrades'][0]['timeRemainingSeconds'] == 101
    return [{'kind': 'quote', 'suit': 'clubs', 'side': 'bid', 'price': 4},
            {'kind': 'cancel', 'suit': 'diamonds', 'side': 'offer'},
            {'kind': 'take', 'suit': 'hearts', 'side': 'offer', 'price': 10}]
