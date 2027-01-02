from dataclasses import replace
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import torch

from figgie_bot.models.market import MarketState
from imitation_learning.strategy_rl.observation import Event, Observation, SUITS, from_market_state
from imitation_learning.strategy_rl.train import learner_inputs
from strategies.inventory_policy import _marginal_payout, goal_probabilities, inventory_edges
from strategies.maker_ppo import load_policy


def snapshot(hand, events=()):
    return Observation(0, hand, 300, (-1,) * 8, (-1,) * 8, (-1,) * 4, (-1,) * 4,
                       230, events, 10000)


class FiggieValuationTests(TestCase):
    def test_black_partner_weighted_by_deal_likelihood(self):
        # Ten spades rule out every deck with eight spades. Three of the
        # nine remaining decks have twelve spades and hence clubs as the goal.
        clubs = 3 * comb(12, 10)
        scale = clubs + 6 * comb(10, 10)
        spades, hearts, actual, diamonds = goal_probabilities(snapshot((10, 0, 0, 0)))
        self.assertAlmostEqual(actual, clubs / scale)
        self.assertAlmostEqual(spades, 2 / scale)
        self.assertAlmostEqual(hearts, diamonds)
        self.assertAlmostEqual(spades + hearts + actual + diamonds, 1.0)

    def test_public_sales_establish_common_suit_even_after_resale(self):
        events = (Event(0, "take", 1, 7, 1, 1000), Event(0, "take", 0, 7, 1, 2000))
        observation = snapshot((10, 0, 0, 0), events)
        self.assertEqual(goal_probabilities(observation), (0, 0, 1, 0))
        # A spade cannot be the goal in that deal. Selling it earns the full bid.
        order = replace(observation, prices=(7,) + (-1,) * 7, owners=(1,) + (-1,) * 7)
        self.assertEqual(inventory_edges(order)[1], 7)

    def test_marginal_value_flips_majority(self):
        # 3/4/1/0 -> 4/3/1/0, earning one card plus the entire 120-chip bonus.
        self.assertEqual(_marginal_payout(5, 3, (0, 0, 0), (4, 1, 0), 1, 1), 130)

    def test_live_and_simulator_learner_inputs_match(self):
        events = (Event(1, "quote", 0, 6, -1, 1000), Event(0, "take", 0, 6, 1, 2000),
                  Event(2, "quote", 3, 8, -1, 3000), Event(0, "take", 3, 8, 2, 4000))
        sim = replace(snapshot((1, 3, 3, 3), events), cash=298,
                      last_fill_prices=(6, 8, -1, -1), fill_ages_ms=(8000, 6000, -1, -1))
        state = MarketState.from_wire({
            "schemaVersion": 1, "playerSeats": [0, 1, 2, 3], "timeRemainingSeconds": 230,
            "self": {"seatId": 0, "cash": 298, "hand": dict(zip(SUITS, sim.hand))},
            "tradeCount": 2, "recentTrades": [
                {"suit": "hearts", "price": 8, "buyer": 0, "seller": 2, "timeRemainingSeconds": 236},
                {"suit": "spades", "price": 6, "buyer": 1, "seller": 0, "timeRemainingSeconds": 238},
            ],
            "quotes": {suit: {"bid": None, "offer": None, "lastPrice": price}
                       for suit, price in zip(SUITS, (6, 8, None, None))},
        })
        live = from_market_state(state)
        self.assertEqual(sim.for_learner(), live)
        config = SimpleNamespace(history=True, detailed_history=True, relative_prices=True)
        for batch in learner_inputs([sim, live], config, "cpu", maker=True):
            self.assertTrue(torch.equal(batch[0], batch[1]))

    def test_old_checkpoint_rejected_before_live_inference(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "old.pt"
            torch.save({"args": {"maker": True}}, path)
            with self.assertRaisesRegex(ValueError, "40-card"):
                load_policy(path, torch.device("cpu"))
