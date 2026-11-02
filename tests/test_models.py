"""Contract checks for the strongly typed strategy boundary."""
from dataclasses import FrozenInstanceError
import unittest
from figgie_bot.models import (
    Action, CancelAction, MarketState, QuoteAction, Side, Suit, TakeAction, action_to_wire, actions_to_wire,
)


def wire_state():
    return {
        'schemaVersion': 1,
        'self': {'seatId': 0, 'cash': 350, 'hand': {'spades': 4, 'clubs': 3, 'diamonds': 1, 'hearts': 2}},
        'quotes': {s.value: {'bid': None, 'offer': None, 'lastPrice': None} for s in Suit},
        'recentTrades': [{'suit': 'hearts', 'price': 7, 'buyer': 0, 'seller': 1, 'timeRemainingSeconds': 101}],
        'timeRemainingSeconds': 100,
    }


class ModelTests(unittest.TestCase):
    def test_nested_models_and_enum_indexing(self):
        raw = wire_state()
        raw['quotes']['hearts']['offer'] = {'seatId': 1, 'price': 10}
        state = MarketState.from_wire(raw)
        self.assertEqual(state.self.cash, 350)
        self.assertEqual(state.self.hand[Suit.HEARTS], 2)
        self.assertEqual(state.quotes.hearts.offer.price, 10)
        self.assertEqual(state.quotes.hearts.offer.seat_id, 1)
        self.assertIsNone(state.quotes.spades.bid)
        self.assertIs(state.recent_trades[0].suit, Suit.HEARTS)
        self.assertEqual(state.recent_trades[0].time_remaining_seconds, 101)
        self.assertEqual(state.time_remaining_seconds, 100)
        self.assertEqual(dict(state.self.hand.items())[Suit.CLUBS], 3)

    def test_models_are_deeply_immutable_and_detached_from_wire(self):
        raw = wire_state()
        state = MarketState.from_wire(raw)
        raw['self']['hand']['hearts'] = 20
        self.assertEqual(state.self.hand.hearts, 2)
        with self.assertRaises(FrozenInstanceError): state.self.cash = 0
        with self.assertRaises(FrozenInstanceError): state.self.hand.hearts = 0
        with self.assertRaises(FrozenInstanceError): state.recent_trades[0].price = 0
        self.assertIsInstance(state.recent_trades, tuple)

    def test_null_fields(self):
        raw = wire_state()
        raw['timeRemainingSeconds'] = None
        raw['recentTrades'][0].update(buyer=None, seller=None, timeRemainingSeconds=None)
        state = MarketState.from_wire(raw)
        self.assertIsNone(state.time_remaining_seconds)
        self.assertIsNone(state.recent_trades[0].buyer)
        self.assertIsNone(state.recent_trades[0].time_remaining_seconds)

    def test_missing_or_invalid_input_rejected_without_coercion(self):
        mutations = [
            lambda s: s['self'].__setitem__('cash', '350'),
            lambda s: s['self'].__setitem__('cash', True),
            lambda s: s['self']['hand'].__setitem__('hearts', -1),
            lambda s: s.__setitem__('schemaVersion', True),
            lambda s: s.__setitem__('schemaVersion', 2),
            lambda s: s.__setitem__('timeRemainingSeconds', float('nan')),
            lambda s: s['quotes'].pop('clubs'),
            lambda s: s['recentTrades'][0].__setitem__('suit', 'invalid'),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                raw = wire_state(); mutate(raw)
                with self.assertRaises(ValueError): MarketState.from_wire(raw)

    def test_typed_actions_serialize_to_existing_browser_contract(self):
        actions: list[Action] = [
            QuoteAction(Suit.CLUBS, Side.BID, 4),
            CancelAction(Suit.DIAMONDS, Side.OFFER),
            TakeAction(Suit.HEARTS, Side.OFFER, 10),
            TakeAction(Suit.SPADES, Side.BID, 8),
        ]
        expected = [
            {'kind': 'quote', 'suit': 'clubs', 'side': 'bid', 'price': 4},
            {'kind': 'cancel', 'suit': 'diamonds', 'side': 'offer'},
            {'kind': 'take', 'suit': 'hearts', 'side': 'offer', 'price': 10},
            {'kind': 'take', 'suit': 'spades', 'side': 'bid', 'price': 8},
        ]
        self.assertEqual(actions_to_wire(actions), expected)
        self.assertEqual(actions_to_wire([]), [])

    def test_invalid_actions_rejected(self):
        for price in (0, 100, True, 8.5, None):
            with self.subTest(price=price), self.assertRaises(ValueError):
                QuoteAction(Suit.HEARTS, Side.BID, price)
        with self.assertRaises(TypeError): TakeAction('hearts', Side.OFFER, 8)
        with self.assertRaises(TypeError): action_to_wire([{'kind': 'cancel', 'suit': 'hearts', 'side': 'bid'}])
        with self.assertRaises(TypeError): actions_to_wire(None)
        with self.assertRaises(TypeError): actions_to_wire(TakeAction(Suit.HEARTS, Side.OFFER, 8))
        with self.assertRaises(TypeError): actions_to_wire([None])
        with self.assertRaises(TypeError): actions_to_wire([CancelAction(Suit.HEARTS, Side.BID)] * 65)


if __name__ == '__main__':
    unittest.main(verbosity=2)
