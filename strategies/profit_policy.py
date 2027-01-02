"""Sandbox strategy that learns a correction to public inventory valuations."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from imitation_learning.strategy_rl.observation import PASS
from .inventory_policy import inventory_edges


class ActorCritic(nn.Module):
    def __init__(self, input_size, action_count):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_size, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh()
        )
        self.actor = nn.Linear(128, action_count)
        self.critic = nn.Linear(128, 1)

    def forward(self, features, legal):
        hidden = self.body(features)
        logits = self.actor(hidden).masked_fill(~legal, -torch.inf)
        return Categorical(logits=logits), self.critic(hidden).squeeze(-1)


HISTORY_LENGTH = 32
TRADE_WIDTH = 15
HISTORY_SIZE = HISTORY_LENGTH * TRADE_WIDTH


def trade_history(observation):
    """Right-align observed transfers, with seats relative to the learner."""
    tokens = np.zeros((HISTORY_LENGTH, TRADE_WIDTH), dtype=np.float32)
    for index, trade in enumerate(reversed(observation.prior_actions[-HISTORY_LENGTH:]), 1):
        row = tokens[-index]
        row[0] = 1
        row[1 + trade.slot // 2] = 1
        row[5 + (trade.seat - observation.seat) % 4] = 1
        row[9 + (trade.maker - observation.seat) % 4] = 1
        row[13] = trade.price / 99
        row[14] = max(0, observation.time_ms - trade.time_ms) / 240000
    return tokens.ravel()


class MarketEncoder(nn.Module):
    """Attend from the current state to the last 32 trades, oldest first."""

    def __init__(self, state_size):
        super().__init__()
        self.state = nn.Linear(state_size, 128)
        self.trade = nn.Linear(TRADE_WIDTH, 128)
        self.position = nn.Parameter(torch.randn(HISTORY_LENGTH, 128) * 0.02)
        # PPO requires repeatable action probabilities during minibatch replay.
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(128, 4, 256, dropout=0, batch_first=True)
            for _ in range(2)
        ])

    def forward(self, features):
        trades = features[:, :HISTORY_SIZE].reshape(-1, HISTORY_LENGTH, TRADE_WIDTH)
        state = self.state(features[:, HISTORY_SIZE:]).unsqueeze(1)
        tokens = torch.cat((state, self.trade(trades) + self.position), dim=1)
        padding = nn.functional.pad(trades[:, :, 0] == 0, (1, 0), value=False)
        for layer in self.layers:
            tokens = layer(tokens, src_key_padding_mask=padding)
        return tokens[:, 0]


class MakerActorCritic(ActorCritic):
    """Learn policy residuals around the maker's one-hot action prior."""

    def __init__(self, input_size, action_count, architecture="mlp", prior_strength=5.0):
        super().__init__(input_size, action_count)
        self.architecture = architecture
        self.prior_strength = prior_strength
        if architecture == "transformer":
            self.body = MarketEncoder(input_size - HISTORY_SIZE)
        elif architecture != "mlp":
            raise ValueError(f"Unknown architecture {architecture}")
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, features, legal):
        hidden = self.body(features)
        prior = features[:, -self.actor.out_features:]
        logits = (self.actor(hidden) + self.prior_strength * prior).masked_fill(~legal, -torch.inf)
        return Categorical(logits=logits), self.critic(hidden).squeeze(-1)


def checkpoint_maker(checkpoint, action_count):
    architecture = checkpoint["args"].get("architecture", "mlp")
    weights = checkpoint["policy"]
    if architecture == "transformer":
        size = weights["body.state.weight"].shape[1] + HISTORY_SIZE
    else:
        size = weights["body.0.weight"].shape[1]
    model = MakerActorCritic(size, action_count, architecture, checkpoint.get("prior_strength", 5.0))
    model.load_state_dict(weights)
    return model.eval()


def profit_priors(observations, device):
    return torch.as_tensor(
        np.stack([inventory_edges(observation) for observation in observations]),
        dtype=torch.float32, device=device,
    )


class ProfitPolicy(ActorCritic):
    """Adjust the public inventory valuation with a learned payout residual."""

    def __init__(self, input_size, action_count, profit_scale=10.0):
        super().__init__(input_size, action_count)
        self.profit_scale = profit_scale
        torch.nn.init.zeros_(self.actor.weight)
        torch.nn.init.zeros_(self.actor.bias)

    def action_edges(self, hidden, priors):
        residual = self.actor(hidden)
        residual = residual - residual[:, PASS:PASS + 1]
        # The prior already includes the exact trade cash flow. The residual
        # learns only the difference in marginal payouts, relative to passing.
        return residual + priors / self.profit_scale

    def forward(self, features, legal, priors):
        hidden = self.body(features)
        logits = self.action_edges(hidden, priors).masked_fill(~legal, -torch.inf)
        return Categorical(logits=logits), self.critic(hidden).squeeze(-1)
