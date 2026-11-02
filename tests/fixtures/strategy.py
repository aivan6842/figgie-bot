"""Test-only strategy. Exercises the real Python worker transport."""
import time
from figgie_bot import __doc__ as package_description
from figgie_bot.models import Action, MarketState, QuoteAction, CancelAction, TakeAction, Side, Suit

assert package_description

print('fixture import diagnostics')


def decide(state: MarketState) -> list[Action]:
    print('fixture decision diagnostics')
    if state.self.cash == 999:
        time.sleep(1)
    if state.self.cash == 998:
        raise ValueError('fixture strategy error')
    if state.self.cash == 997:
        return [QuoteAction(Suit.HEARTS, Side.BID, 100)]
    if state.self.cash == 996:
        return None  # type: ignore[return-value] -- exercise runtime validation
    if state.self.cash == 995:
        return {'kind': 'take', 'suit': 'hearts', 'side': 'offer', 'price': 10}  # type: ignore[return-value]
    assert state.self.hand.spades == 4 and state.self.hand[Suit.HEARTS] == 2
    assert state.quotes.hearts.offer is not None and state.quotes.hearts.offer.price == 10
    assert state.quotes.spades.bid is None
    assert state.recent_trades[0].time_remaining_seconds == 101
    if state.self.cash == 994:
        return [QuoteAction(Suit.CLUBS, Side.BID, 4)]
    if state.self.cash == 993:
        return [CancelAction(Suit.DIAMONDS, Side.OFFER)]
    if state.self.cash == 992:
        return [TakeAction(Suit.SPADES, Side.BID, 8)]
    if state.self.cash == 991:
        return [QuoteAction(Suit.CLUBS, Side.BID, 4), CancelAction(Suit.DIAMONDS, Side.OFFER)]
    return [TakeAction(Suit.HEARTS, Side.OFFER, 10)]
