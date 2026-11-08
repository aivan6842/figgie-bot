"""Test-only strategy. Exercises the real Python worker transport."""
import time
from figgie_bot import __doc__ as package_description
from figgie_bot.models.actions import Action, QuoteAction, CancelAction, TakeAction
from figgie_bot.models.common import Side, Suit
from figgie_bot.models.market import MarketState
from figgie_bot.models.strategy import BaseStrategy

assert package_description

print('fixture import diagnostics')


class Strategy(BaseStrategy):
    def initialize(self, initial_state: MarketState) -> None:
        pass

    def decide(self, state: MarketState) -> list[Action]:
        print('fixture decision diagnostics')
        if state.self.cash == 999:
            time.sleep(1)
        if state.self.cash == 998:
            raise ValueError('fixture strategy error')
        if state.self.cash == 997:
            return [QuoteAction(suit=Suit.HEARTS, side=Side.BID, price=100)]
        if state.self.cash == 996:
            return None  # type: ignore[return-value] -- exercise runtime validation
        if state.self.cash == 995:
            return {'kind': 'take', 'suit': 'hearts', 'side': 'offer', 'price': 10}  # type: ignore[return-value]
        assert state.self.hand.spades == 4 and state.self.hand[Suit.HEARTS] == 2
        assert state.quotes.hearts.offer is not None and state.quotes.hearts.offer.price == 10
        assert state.quotes.spades.bid is None
        assert state.recent_trades[0].time_remaining_seconds == 101
        if state.self.cash == 994:
            return [QuoteAction(suit=Suit.CLUBS, side=Side.BID, price=4)]
        if state.self.cash == 993:
            return [CancelAction(suit=Suit.DIAMONDS, side=Side.OFFER)]
        if state.self.cash == 992:
            return [TakeAction(suit=Suit.SPADES, side=Side.BID, price=8)]
        if state.self.cash == 991:
            return [QuoteAction(suit=Suit.CLUBS, side=Side.BID, price=4), CancelAction(suit=Suit.DIAMONDS, side=Side.OFFER)]
        return [TakeAction(suit=Suit.HEARTS, side=Side.OFFER, price=10)]
