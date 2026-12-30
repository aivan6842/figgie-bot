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


class MakerActorCritic(ActorCritic):
    """Learn policy residuals around the maker's one-hot action prior."""

    def __init__(self, input_size, action_count):
        super().__init__(input_size, action_count)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, features, legal):
        hidden = self.body(features)
        prior = features[:, -self.actor.out_features:]
        logits = (self.actor(hidden) + 5.0 * prior).masked_fill(~legal, -torch.inf)
        return Categorical(logits=logits), self.critic(hidden).squeeze(-1)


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
