import pickle
import unittest
from math import comb
from itertools import product

import numpy as np

from figgie_bot.models.common import Suit
from figgie_bot.models.market import MarketState, Trade
from strategies.bayesian_strat import Strategy, COUNTS, TARGETS, payout


def state(trades=(), count=0, hand=None, players=(0, 1, 2, 3)):
    return MarketState.from_wire(dict(schemaVersion=1, playerSeats=list(players), tradeCount=count,
        self=dict(seatId=0, cash=350, hand=hand or dict(spades=3, clubs=2, diamonds=3, hearts=2)),
        quotes={s.value: dict(bid=None, offer=None, lastPrice=None) for s in Suit},
        recentTrades=list(trades), timeRemainingSeconds=200))


def trade(buyer=1, seller=2, price=8):
    return Trade(suit=Suit.HEARTS, buyer=buyer, seller=seller, price=price, time_remaining_seconds=199)


class BayesianTests(unittest.TestCase):
    def strategy(self):
        strategy = Strategy(samples_per_configuration=30)
        strategy.initialize(state())
        return strategy

    def test_configurations_and_conservation(self):
        s = self.strategy()
        matrix = s.compute_configuration_priors(state().self.hand)
        self.assertEqual(np.count_nonzero(matrix), 12)
        np.testing.assert_allclose(matrix.sum(axis=1), s.compute_priors(state().self.hand))
        np.testing.assert_array_equal(s.hands.sum(axis=1), COUNTS[s.config])
        self.assertTrue(np.all(s.hands.sum(axis=2) == 10))
        self.assertAlmostEqual(s.weights.sum(), 1)
        self.assertTrue(np.all(matrix.diagonal() > 0))

    def test_payout_ties_and_transfer(self):
        np.testing.assert_allclose(payout(np.array([[3, 3, 2, 2], [4, 2, 2, 2]]), np.array([10, 10]), 0), [80, 140])
        s = self.strategy()
        # Force one known world: buying from the tied leader breaks the tie.
        s.weights[:] = 0
        i = next(i for i, d in enumerate(s.config) if COUNTS[d, 0] == 10 and d // 3 == 0)
        s.weights[i] = 1
        s.hands[i, :, 0] = [3, 3, 2, 2]
        self.assertEqual(s.trade_value(Suit.SPADES, 1, True), 60)
        self.assertEqual(s.trade_value(Suit.SPADES, 1, False), 60)

    def test_duplicate_snapshot_and_identical_distinct_trades(self):
        s = self.strategy()
        event = trade()
        s.decide(state((event,), 1))
        weights, hands = s.weights.copy(), s.hands.copy()
        s.decide(state((event,), 1))
        np.testing.assert_array_equal(s.weights, weights)
        np.testing.assert_array_equal(s.hands, hands)
        s.decide(state((event, event), 2))
        self.assertIsNone(s.blocked_reason)
        self.assertEqual(len(s.history), 2)
        active = s.weights > 0
        np.testing.assert_array_equal(s.hands[active].sum(axis=1), COUNTS[s.config[active]])
        self.assertFalse(np.allclose(s.weights, weights))

    def test_fail_closed_and_midround(self):
        s = self.strategy()
        self.assertEqual(s.decide(state(count=31)), [])
        self.assertIn('gap', s.blocked_reason)
        s = Strategy()
        s.initialize(state((trade(),), 1))
        self.assertIn('fresh deal', s.blocked_reason)

    def test_pickle_and_reproducibility(self):
        s = self.strategy()
        restored = pickle.loads(pickle.dumps(s))
        np.testing.assert_array_equal(s.hands, self.strategy().hands)
        s.decide(state((trade(),), 1))
        restored.decide(state((trade(),), 1))
        np.testing.assert_array_equal(s.weights, restored.weights)

    def test_quotes_do_not_update_beliefs(self):
        s = self.strategy()
        raw = state().model_dump()
        raw['quotes']['hearts']['offer'] = dict(seat_id=1, price=99)
        raw['quotes']['hearts']['bid'] = dict(seat_id=2, price=1)
        before = s.weights.copy()
        s.decide(MarketState.model_validate(raw))
        np.testing.assert_array_equal(s.weights, before)

    def test_five_players(self):
        s = Strategy(samples_per_configuration=5)
        s.initialize(state(players=(0, 1, 2, 3, 4), hand=dict(spades=2, clubs=2, diamonds=2, hearts=2)))
        self.assertIsNone(s.blocked_reason)
        self.assertTrue(np.all(s.hands.sum(axis=2) == 8))

    def test_sell_ev_matches_exact_initial_count_enumeration(self):
        s = Strategy(samples_per_configuration=3000)
        s.initialize(state())
        exact = 0.0
        for d in range(12):
            if TARGETS[d] != 0:
                continue
            total = int(COUNTS[d, 0])
            remaining = total - 3
            for a, b in product(range(11), repeat=2):
                c = remaining - a - b
                if not 0 <= c <= 10:
                    continue
                probability = comb(10, a) * comb(10, b) * comb(10, c) / comb(30, remaining)
                before = payout(np.array([[3, a, b, c]]), np.array([total]), 0)[0]
                after = payout(np.array([[2, a + 1, b, c]]), np.array([total]), 0)[0]
                exact += s.config_prior[d] * probability * (before - after)
        self.assertAlmostEqual(s.trade_value(Suit.SPADES, 1, False), exact, delta=0.5)

    def test_profitable_sale_and_cash_inventory_limits(self):
        s = self.strategy()
        raw = state().model_dump()
        raw['quotes']['spades']['bid'] = dict(seat_id=1, price=99)
        actions = s.decide(MarketState.model_validate(raw))
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].price, 99)
        raw['quotes']['spades']['bid'] = None
        raw['quotes']['hearts']['offer'] = dict(seat_id=1, price=1)
        raw['self']['cash'] = 0
        self.assertEqual(s.decide(MarketState.model_validate(raw)), [])
