"""Sell bids >= 10 and buy offers <= 3. Run with --strategy strategies/simple.py."""
from figgie_bot.models.actions import Action, TakeAction, QuoteAction
from figgie_bot.models.common import Side
from figgie_bot.models.market import MarketState
from figgie_bot.models.strategy import BaseStrategy


class Strategy(BaseStrategy):
    def initialize(self, initial_state: MarketState) -> None:
        pass

    def decide(self, state: MarketState) -> list[Action]:
        """Collect matching trades, using existing cash/cards rather than pending fills."""
        for suit, market in state.quotes.items():
            bid = market.bid
            if not bid or bid.seat_id == state.self.seat_id or state.self.hand[suit] <= 0:
                continue

            if bid.price >= 10:
                return [TakeAction(suit=suit, side=Side.BID, price=bid.price)]

        cash = state.self.cash
        for suit, market in state.quotes.items():
            offer = market.offer
            if not offer or offer.seat_id == state.self.seat_id or cash < offer.price:
                continue

            if offer.price <= 3:
                # Taking an offer buys from its owner.
                return [TakeAction(suit=suit, side=Side.OFFER, price=offer.price)]

        actions: list[Action] = []
        for suit, market in state.quotes.items():
            offer = market.offer
            offer_quote = None
            if not offer and state.self.hand[suit] > 0:
                offer_quote = QuoteAction(
                                suit=suit, side=Side.OFFER, price=15
                            )
            elif offer and offer.seat_id != state.self.seat_id and state.self.hand[suit] > 0 and offer.price - 1 >= 11:
                offer_quote = QuoteAction(
                    suit=suit, side=Side.OFFER, price=offer.price - 1
                )
            if offer_quote:
                actions.append(offer_quote)

            bid_quote = None
            bid = market.bid
            if not bid and cash >= 1:
                bid_quote = QuoteAction(
                    suit=suit, side=Side.BID, price=1
                )
            elif bid and bid.seat_id != state.self.seat_id and cash >= bid.price + 1 and bid.price + 1 <= 5:
                bid_quote = QuoteAction(
                    suit=suit, side=Side.BID, price=bid.price + 1
                )
            if bid_quote:
                actions.append(bid_quote)

        return actions
