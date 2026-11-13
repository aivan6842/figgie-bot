"""Particle inference and immediate-settlement EV; see strategies/README.md."""
from functools import lru_cache
import json
from math import comb, prod
from typing import Optional

import numpy as np

from figgie_bot.models.actions import Action, TakeAction
from figgie_bot.models.common import Side, Suit
from figgie_bot.models.market import Hand, MarketState
from figgie_bot.models.strategy import BaseStrategy

SUITS = tuple(Suit)
CONFIGS = tuple((t, e) for t in range(4) for e in range(4)
                if SUITS[e] != Suit.common_suit(SUITS[t]))
COUNTS = np.array([[12 if s == SUITS.index(Suit.common_suit(SUITS[t]))
                    else 8 if s == e else 10 for s in range(4)] for t, e in CONFIGS])
TARGETS = np.array([t for t, _ in CONFIGS])


@lru_cache(maxsize=4096)
def configuration_weights(hand):
    weights = np.array([prod(comb(int(n), h) if h <= n else 0
                             for n, h in zip(counts, hand)) for counts in COUNTS], float)
    if weights.sum() == 0:
        raise ValueError('Hand is incompatible with every deck configuration')
    return weights / weights.sum()


def payout(goal_counts, goal_total, seat):
    """Vectorized settlement including equal shares for tied leaders."""
    winners = goal_counts == goal_counts.max(axis=1, keepdims=True)
    return (10 * goal_counts[:, seat] + (200 - 10 * goal_total)
            * winners[:, seat] / winners.sum(axis=1))


class Strategy(BaseStrategy):
    def _report(self, status, **details):
        """Worker redirects stdout to the server terminal, keeping JSON transport safe."""
        report = dict(status=status, **details)
        if report != getattr(self, '_last_report', None):
            print('[bayesian] ' + json.dumps(report), flush=True)
            self._last_report = report

    def __init__(self, seed: Optional[int] = 42, samples_per_configuration=1000,
                 margin=2.0, noise=0.25, price_scale=8.0):
        if samples_per_configuration < 1 or not 0 < noise <= 1 or price_scale <= 0 or margin < 0:
            raise ValueError('Invalid Bayesian strategy parameters')
        self.seed = seed
        self.samples_per_configuration = samples_per_configuration
        self.margin, self.noise, self.price_scale = margin, noise, price_scale

    def compute_configuration_priors(self, initial_hand):
        result = np.zeros((4, 4))
        for (t, e), w in zip(CONFIGS, configuration_weights(tuple(initial_hand[s] for s in SUITS))):
            result[t, e] = w
        return result

    def compute_priors(self, initial_hand):
        return self.compute_configuration_priors(initial_hand).sum(axis=1)

    def hand_likelihood_weight(self, initial_hand, target_suit):
        return float(sum(prod(comb(int(n), initial_hand[s]) if initial_hand[s] <= n else 0
                              for n, s in zip(counts, SUITS))
                         for (t, _), counts in zip(CONFIGS, COUNTS) if SUITS[t] == target_suit))

    def initialize(self, initial_state: MarketState) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.history = []
        self.processed = 0
        self.blocked_reason = None
        self.diagnostics = {}
        self.initial_hand = np.array([initial_state.self.hand[s] for s in SUITS])
        self.seats = initial_state.player_seats
        if (len(self.seats) not in (4, 5) or len(set(self.seats)) != len(self.seats)
                or initial_state.self.seat_id not in self.seats):
            self.blocked_reason = 'A complete, unique player roster is required'
        elif initial_state.trade_count != 0 or initial_state.recent_trades:
            self.blocked_reason = 'Attach at a fresh deal; mid-round initialization is unsupported'
        elif self.initial_hand.sum() != 40 // len(self.seats):
            self.blocked_reason = 'Initial hand does not match the deal size'
        if self.blocked_reason:
            self.diagnostics = {'blocked_reason': self.blocked_reason}
            self._report('blocked', reason=self.blocked_reason,
                         player_seats=list(self.seats), trade_count=initial_state.trade_count)
            return
        self.me = self.seats.index(initial_state.self.seat_id)
        self.config_prior = configuration_weights(tuple(self.initial_hand))
        self._generate()
        self._replay()
        self._report('ready', worlds=len(self.config), player_seats=list(self.seats))

    def _generate(self):
        """Stratified prior proposals; arrays indexed by world, seat, suit."""
        self.config = np.repeat(np.arange(12), self.samples_per_configuration)
        self.initial_hands = np.zeros((len(self.config), len(self.seats), 4), dtype=np.int16)
        self.initial_hands[:, self.me] = self.initial_hand
        size = 40 // len(self.seats)
        for d, counts in enumerate(COUNTS):
            if self.config_prior[d] == 0:
                continue
            deck = np.repeat(np.arange(4), counts - self.initial_hand)
            for k in range(self.samples_per_configuration):
                cards = self.rng.permutation(deck)
                offset = 0
                for seat in range(len(self.seats)):
                    if seat == self.me:
                        continue
                    self.initial_hands[d * self.samples_per_configuration + k, seat] = np.bincount(
                        cards[offset:offset + size], minlength=4)
                    offset += size
        # Opponents only see their own initial hand. This deliberately simple
        # behavior model does not grant access to the world's actual target.
        self.values = np.zeros_like(self.initial_hands, dtype=float)
        for i in np.flatnonzero(self.config_prior[self.config] > 0):
            for seat in range(len(self.seats)):
                p = configuration_weights(tuple(self.initial_hands[i, seat]))
                self.values[i, seat] = 10 * np.bincount(TARGETS, weights=p, minlength=4)

    def _replay(self):
        self.hands = self.initial_hands.copy()
        self.weights = self.config_prior[self.config] / self.samples_per_configuration
        for trade in self.history:
            s = SUITS.index(trade.suit)
            buyer, seller = self.seats.index(trade.buyer), self.seats.index(trade.seller)
            valid = self.hands[:, seller, s] > 0
            # Proper discrete price likelihood conditional on the observed pair
            # and suit. Unknown aggressor: equal mixture of buyer/seller centers.
            # Own behavior supplies no independent evidence about hidden hands.
            actors = [a for a in (buyer, seller) if a != self.me]
            prices = np.arange(1, 100)
            likelihood = np.zeros(len(self.config))
            for actor in actors:
                density = np.exp(-np.abs(prices[None, :] - self.values[:, actor, s, None])
                                 / self.price_scale)
                likelihood += density[:, trade.price - 1] / density.sum(axis=1) / len(actors)
            likelihood = (1 - self.noise) * likelihood + self.noise / 99
            self.weights *= valid * likelihood
            total = self.weights.sum()
            if total <= 0:
                return False
            self.weights /= total
            active = self.weights > 0
            self.hands[active, seller, s] -= 1
            self.hands[active, buyer, s] += 1
        self.belief_distribution = np.bincount(TARGETS[self.config], weights=self.weights, minlength=4)
        self.ess = 1 / np.square(self.weights).sum()
        return True

    def trade_value(self, suit, counterparty, buying):
        s, other = SUITS.index(suit), self.seats.index(counterparty)
        seller = other if buying else self.me
        valid = (self.hands[:, seller, s] > 0) & (self.weights > 0)
        weights = self.weights * valid
        if weights.sum() == 0:
            return None
        weights /= weights.sum()
        goals = TARGETS[self.config]
        counts = np.take_along_axis(self.hands, goals[:, None, None], axis=2)[:, :, 0]
        total = COUNTS[self.config, goals]
        before = payout(counts, total, self.me)
        after_counts = counts.copy()
        delta = (goals == s).astype(int) * (1 if buying else -1)
        after_counts[:, self.me] += delta
        after_counts[:, other] -= delta
        change = payout(after_counts, total, self.me) - before
        return float(weights @ (change if buying else -change))

    def decide(self, state: MarketState) -> list[Action]:
        if self.blocked_reason:
            self._report('blocked', reason=self.blocked_reason)
            return []
        try:
            if state.player_seats != self.seats or state.trade_count is None:
                raise ValueError('Roster changed or trade counter missing')
            count = state.trade_count
            new = count - self.processed
            if new < 0 or new > len(state.recent_trades):
                raise ValueError('Trade history gap or round reset; restart at the next deal')
            # Adapter history is newest first. Compare overlap to detect rewrites.
            snapshot = list(reversed(state.recent_trades))
            overlap = len(snapshot) - new
            if overlap > len(self.history) or (overlap and self.history[-overlap:] != snapshot[:overlap]):
                raise ValueError('Trade history changed unexpectedly')
            for trade in snapshot[overlap:]:
                if trade.buyer not in self.seats or trade.seller not in self.seats or trade.buyer == trade.seller:
                    raise ValueError('Trade counterparties are missing or invalid')
                self.history.append(trade)
            if new:
                valid = self._replay()
                if not valid or self.ess < len(self.config) * 0.15:
                    # Fresh prior proposals, reweighted by the entire history.
                    # Unlike duplicating particles, this can restore lost support.
                    self._generate()
                    valid = self._replay()
                if not valid:
                    raise ValueError('No sampled worlds explain the observed history')
            self.processed = count
            observed = np.array([state.self.hand[s] for s in SUITS])
            if not np.all(self.hands[self.weights > 0, self.me] == observed):
                raise ValueError('Observed hand disagrees with recorded transfers')
        except ValueError as error:
            self.blocked_reason = str(error)
            self.diagnostics = {'blocked_reason': self.blocked_reason}
            self._report('blocked', reason=self.blocked_reason)
            return []
        best, best_profit = None, self.margin
        estimates = []
        for suit, market in state.quotes.items():
            for buying, quote in ((True, market.offer), (False, market.bid)):
                if quote is None or quote.seat_id == state.self.seat_id or quote.seat_id not in self.seats:
                    continue
                if (buying and state.self.cash < quote.price) or (not buying and state.self.hand[suit] == 0):
                    continue
                value = self.trade_value(suit, quote.seat_id, buying)
                if value is None:
                    continue
                profit = value - quote.price if buying else quote.price - value
                estimates.append(dict(suit=suit.value, buying=buying, value=value, price=quote.price, profit=profit))
                if profit > best_profit:
                    best_profit = profit
                    best = TakeAction(suit=suit, side=Side.OFFER if buying else Side.BID, price=quote.price)
        self.diagnostics = dict(target_probabilities=self.belief_distribution.tolist(), ess=self.ess,
                                trades=self.processed, estimates=estimates)
        self._report('take' if best else 'waiting',
                     reason=('profitable quote' if best else 'no eligible quotes' if not estimates
                             else 'no quote exceeds the profit margin'),
                     margin=self.margin, estimates=[{**e, 'value': round(e['value'], 3),
                                                     'profit': round(e['profit'], 3)} for e in estimates])
        return [best] if best else []
