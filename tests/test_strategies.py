"""Exercise the user's threshold strategy against typed market states."""
import pathlib
import tempfile
import unittest
from figgie_bot.models.actions import TakeAction, QuoteAction
from figgie_bot.models.common import Side, Suit
from figgie_bot.models.market import MarketState
from figgie_bot.models.strategy import BaseStrategy
from strategies.simple import Strategy as SimpleStrategy
from strategies.observe import Strategy as ObserveStrategy

decide = SimpleStrategy().decide
observe = ObserveStrategy().decide


def state(cash=350):
    return {
        'schemaVersion': 1,
        'self': {'seatId':0,'cash':cash,'hand':{'spades':1,'clubs':1,'diamonds':0,'hearts':1}},
        'quotes': {s.value:{'bid':None,'offer':None,'lastPrice':None} for s in Suit},
        'recentTrades': [], 'timeRemainingSeconds':100,
    }


class StrategyTests(unittest.TestCase):
    def test_base_strategy_requires_both_lifecycle_methods(self):
        class OnlyInitialize(BaseStrategy):
            def initialize(self, initial_state): pass

        class OnlyDecide(BaseStrategy):
            def decide(self, state): return []

        for strategy_class in (BaseStrategy, OnlyInitialize, OnlyDecide):
            with self.subTest(strategy=strategy_class), self.assertRaises(TypeError):
                strategy_class()
        self.assertIsInstance(SimpleStrategy(), BaseStrategy)
        self.assertIsInstance(ObserveStrategy(), BaseStrategy)

    def test_worker_rejects_unrelated_and_incomplete_strategies(self):
        from figgie_bot.worker import load_strategy

        sources = [
            ('class Strategy:\n'
             '    def initialize(self, state): pass\n'
             '    def decide(self, state): return []\n', 'inheriting from BaseStrategy'),
            ('from figgie_bot.models.strategy import BaseStrategy\n'
             'class Strategy(BaseStrategy):\n'
             '    def decide(self, state): return []\n', 'initialize'),
            ('from figgie_bot.models.strategy import BaseStrategy\n'
             'class Strategy(BaseStrategy):\n'
             '    def initialize(self, state): pass\n', 'decide'),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / 'strategy.py'
            for source, error in sources:
                with self.subTest(source=source):
                    path.write_text(source)
                    with self.assertRaisesRegex(TypeError, error):
                        load_strategy(path)

    def test_empty_books_only_offer_owned_cards(self):
        typed=MarketState.from_wire(state())
        actions=decide(typed)
        self.assertEqual(observe(typed),[])
        self.assertTrue(actions)
        for action in actions:
            self.assertIsInstance(action,QuoteAction)
            if action.side is Side.OFFER:
                self.assertGreater(typed.self.hand[action.suit],0)
                self.assertEqual(action.price,15)
            else:
                self.assertEqual(action.price,1)

    def test_sell_other_players_bid_has_priority(self):
        raw=state()
        raw['quotes']['spades']['bid']={'seatId':1,'price':10}
        raw['quotes']['clubs']['bid']={'seatId':2,'price':12}
        raw['quotes']['diamonds']['offer']={'seatId':3,'price':3}
        self.assertEqual(decide(MarketState.from_wire(raw)),[TakeAction(suit=Suit.SPADES,side=Side.BID,price=10)])

    def test_ignores_own_quotes_and_cards_not_owned(self):
        raw=state()
        raw['quotes']['spades']['bid']={'seatId':0,'price':15}
        raw['quotes']['clubs']['offer']={'seatId':0,'price':1}
        raw['quotes']['diamonds']['bid']={'seatId':1,'price':15}
        self.assertFalse(any(isinstance(a,TakeAction) for a in decide(MarketState.from_wire(raw))))

    def test_buy_other_players_offer(self):
        raw=state(cash=3)
        raw['quotes']['clubs']['offer']={'seatId':2,'price':3}
        self.assertEqual(decide(MarketState.from_wire(raw)),[TakeAction(suit=Suit.CLUBS,side=Side.OFFER,price=3)])

    def test_thresholds(self):
        raw=state()
        raw['quotes']['spades']['bid']={'seatId':1,'price':9}
        raw['quotes']['clubs']['offer']={'seatId':1,'price':4}
        self.assertFalse(any(isinstance(a,TakeAction) for a in decide(MarketState.from_wire(raw))))

    def test_quote_price_must_be_affordable(self):
        raw=state(cash=2)
        raw['quotes']['clubs']['bid']={'seatId':1,'price':2}
        actions=decide(MarketState.from_wire(raw))
        self.assertFalse(any(a.suit is Suit.CLUBS and a.side is Side.BID for a in actions))
        self.assertFalse(any(a.side is Side.BID for a in decide(MarketState.from_wire(state(cash=0)))))


if __name__ == '__main__': unittest.main(verbosity=2)
