"""Contract checks for the strongly typed strategy boundary."""
from pydantic import ValidationError
import unittest
import pickle
from figgie_bot.models.actions import Action, CancelAction, QuoteAction, TakeAction
from figgie_bot.models.common import Side, Suit
from figgie_bot.models.market import MarketState
from figgie_bot.models.wire import action_to_wire, actions_to_wire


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
        with self.assertRaises(ValidationError): state.self.cash = 0
        with self.assertRaises(ValidationError): state.self.hand.hearts = 0
        with self.assertRaises(ValidationError): state.recent_trades[0].price = 0
        self.assertIsInstance(state.recent_trades, tuple)

    def test_direct_construction_uses_the_same_constraints(self):
        from figgie_bot.models.market import PlayerState, Quote

        with self.assertRaises(ValidationError):
            Quote(seat_id=5, price=10)
        with self.assertRaises(ValidationError):
            PlayerState(seat_id=0, cash='350', hand=MarketState.from_wire(wire_state()).self.hand)
        with self.assertRaises(ValidationError):
            CancelAction(suit=Suit.HEARTS, side=Side.BID, kind='take')

    def test_limits_and_strict_time_validation(self):
        for field, value in [('recentTrades', wire_state()['recentTrades'] * 31),
                             ('timeRemainingSeconds', True),
                             ('timeRemainingSeconds', '100'),
                             ('timeRemainingSeconds', float('inf'))]:
            with self.subTest(field=field, value=value):
                raw = wire_state()
                raw[field] = value
                with self.assertRaises(ValidationError):
                    MarketState.from_wire(raw)

    def test_serialization_revalidates_constructed_or_copied_actions(self):
        action = QuoteAction(suit=Suit.HEARTS, side=Side.BID, price=8)
        invalid = action.model_copy(update={'price': 100})
        with self.assertRaises(ValidationError):
            actions_to_wire([action, invalid])
        with self.assertRaises(TypeError):
            actions_to_wire([{'kind': 'cancel', 'suit': 'hearts', 'side': 'bid'}])

    def test_complete_market_state_can_be_checkpointed(self):
        state = MarketState.from_wire(wire_state())
        restored = pickle.loads(pickle.dumps(state))
        self.assertEqual(restored, state)
        self.assertEqual(restored.self.hand[Suit.HEARTS], 2)
        self.assertIsNone(restored.quotes.hearts.offer)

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
            QuoteAction(suit=Suit.CLUBS, side=Side.BID, price=4),
            CancelAction(suit=Suit.DIAMONDS, side=Side.OFFER),
            TakeAction(suit=Suit.HEARTS, side=Side.OFFER, price=10),
            TakeAction(suit=Suit.SPADES, side=Side.BID, price=8),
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
                QuoteAction(suit=Suit.HEARTS, side=Side.BID, price=price)
        with self.assertRaises(ValidationError): TakeAction(suit='hearts', side=Side.OFFER, price=8)
        with self.assertRaises(TypeError): action_to_wire([{'kind': 'cancel', 'suit': 'hearts', 'side': 'bid'}])
        with self.assertRaises((TypeError, ValidationError)): actions_to_wire(None)
        with self.assertRaises((TypeError, ValidationError)): actions_to_wire(TakeAction(suit=Suit.HEARTS, side=Side.OFFER, price=8))
        with self.assertRaises((TypeError, ValidationError)): actions_to_wire([None])
        with self.assertRaises((TypeError, ValidationError)): actions_to_wire([CancelAction(suit=Suit.HEARTS, side=Side.BID)] * 65)


if __name__ == '__main__':
    unittest.main(verbosity=2)
