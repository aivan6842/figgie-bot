"""Run a trained maker PPO checkpoint through the live browser adapter."""

from functools import lru_cache
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from figgie_bot.models.actions import QuoteAction, TakeAction
from figgie_bot.models.common import Side, Suit
from figgie_bot.models.strategy import BaseStrategy
from imitation_learning.paths import STRATEGY_ARTIFACTS
from imitation_learning.strategy_rl.observation import PASS, SLOTS, SUITS, from_market_state
from imitation_learning.strategy_rl.train import check_ruleset, learner_inputs
from strategies.maker_policy import ACTION_COUNT, PRICE_OFFSETS, QUOTE_START, quote_prices
from strategies.profit_policy import checkpoint_maker

@lru_cache(maxsize=1)
def load_policy(path, device):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requires CUDA to be available to PyTorch")
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    check_ruleset(checkpoint)
    if checkpoint["args"].get("algorithm", "ppo") != "ppo" or not checkpoint["args"].get("maker"):
        raise ValueError("FIGGIE_PPO_CHECKPOINT must point to a quote-capable PPO checkpoint")
    model = checkpoint_maker(checkpoint, ACTION_COUNT)
    return model.to(device).eval(), SimpleNamespace(**checkpoint["feature_configuration"])


def observe_live(state, trades):
    """Extend a newest-first trade history only from a consistent live snapshot."""
    if (len(state.player_seats) != 4 or set(state.player_seats) != {0, 1, 2, 3}
            or state.self.seat_id not in state.player_seats or state.trade_count is None):
        raise ValueError("Incomplete four-player state")
    recent = state.recent_trades
    new = state.trade_count - len(trades)
    if not 0 <= new <= len(recent) or recent[new:] != trades[:len(recent) - new]:
        raise ValueError("Trade history gap")
    if any(t.buyer not in state.player_seats or t.seller not in state.player_seats
           for t in recent[:new]):
        raise ValueError("Missing trade counterparty")
    trades = recent[:new] + trades
    return from_market_state(state, newest_first_trades=trades), trades


def decode_action(observation, action):
    if action == PASS:
        return []

    if action < QUOTE_START:
        slot = action - 1
        action_type = TakeAction
        price = observation.prices[slot]
    else:
        band, slot = divmod(action - QUOTE_START, SLOTS)
        action_type = QuoteAction
        price = quote_prices(observation, PRICE_OFFSETS[band])[slot]
    return [action_type(suit=Suit(SUITS[slot // 2]),
                        side=Side.OFFER if slot % 2 else Side.BID, price=price)]


class Strategy(BaseStrategy):
    def initialize(self, initial_state):
        configured = os.environ.get("FIGGIE_PPO_CHECKPOINT")
        self.path = Path(configured).expanduser().resolve() if configured else STRATEGY_ARTIFACTS / "maker-ppo-figgie.pt"
        self.device = torch.device(os.environ.get("FIGGIE_DEVICE", "cpu"))
        load_policy(self.path, self.device)
        self.trades = ()
        self.history_gap = False

    def decide(self, state):
        if self.history_gap or state.trade_count is None or len(state.player_seats) != 4:
            return []
        if set(state.player_seats) != {0, 1, 2, 3} or state.self.seat_id not in state.player_seats:
            return []
        try:
            observation, self.trades = observe_live(state, self.trades)
        except ValueError:
            self.history_gap = True
            return []
        model, configuration = load_policy(self.path, self.device)
        with torch.inference_mode():
            features, legal = learner_inputs([observation], configuration, self.device, maker=True, architecture=model.architecture)
            distribution, _ = model(features, legal)
            action = distribution.logits.argmax(dim=-1).item()
        return decode_action(observation, action)
