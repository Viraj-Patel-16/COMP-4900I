"""Actor and critic networks.

All agents share one actor (full parameter sharing). The actor is modular so
that the baselines and every ablation use the same building blocks and differ
only in which components are switched on:

  own encoder   : native 16-dim obs (+ previous commanded action if memory is on)
  teammate set  : Deep Sets over {(p_j - p_i, v_j - v_i)}, sum + max pooling (C2)
  core          : GRU (C3) or a plain tanh layer
  head          : tanh layer -> mean of a Gaussian over the 2D force

The critic is centralised (MAPPO): it sees all agents' native observations,
concatenated in a fixed agent order, plus the freeze state when C4 is on.
"""

from __future__ import annotations

import torch
from torch import nn

from .env import ACTION_DIM, BASE_OBS_DIM, ORACLE_FEAT_DIM, TEAMMATE_FEAT_DIM


def _layer(i, o, gain=2**0.5):
    lin = nn.Linear(i, o)
    nn.init.orthogonal_(lin.weight, gain)
    nn.init.zeros_(lin.bias)
    return lin


class Actor(nn.Module):
    def __init__(self, use_set: bool, use_memory: bool, hidden: int = 128, set_hidden: int = 64, init_log_std: float = -0.5, use_oracle: bool = False):
        super().__init__()
        self.use_oracle = use_oracle  # reference only: the actor is told the true freeze state
        self.use_set = use_set
        self.use_memory = use_memory  # GRU + previous action as input
        self.hidden = hidden
        own_in = BASE_OBS_DIM + (ACTION_DIM if use_memory else 0) + (ORACLE_FEAT_DIM if use_oracle else 0)
        self.own = nn.Sequential(_layer(own_in, hidden), nn.Tanh())
        core_in = hidden
        if use_set:
            self.phi = nn.Sequential(
                _layer(TEAMMATE_FEAT_DIM, set_hidden), nn.Tanh(), _layer(set_hidden, set_hidden), nn.Tanh()
            )
            core_in += 2 * set_hidden
        if use_memory:
            self.core = nn.GRU(core_in, hidden)
        else:
            self.core = nn.Sequential(_layer(core_in, hidden), nn.Tanh())
        self.head = nn.Sequential(_layer(hidden, hidden), nn.Tanh(), _layer(hidden, ACTION_DIM, gain=0.01))
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), init_log_std))

    def init_hidden(self, batch: int) -> torch.Tensor | None:
        return torch.zeros(batch, self.hidden) if self.use_memory else None

    def _features(self, obs, prev_action, teammates, oracle=None):
        x = obs if not self.use_memory else torch.cat([obs, prev_action], dim=-1)
        if self.use_oracle:
            x = torch.cat([x, oracle], dim=-1)
        z = self.own(x)
        if self.use_set:
            e = self.phi(teammates)  # [..., n-1, set_hidden]
            z = torch.cat([z, e.sum(-2), e.max(-2).values], dim=-1)
        return z

    def step(self, obs, prev_action, teammates, h, oracle=None):
        """One step for a flat batch [B, ...]. Returns (mean, new_h)."""
        z = self._features(obs, prev_action, teammates, oracle)
        if self.use_memory:
            out, h = self.core(z.unsqueeze(0), h.unsqueeze(0))
            out, h = out.squeeze(0), h.squeeze(0)
        else:
            out = self.core(z)
        return self.head(out), h

    def sequence(self, obs, prev_action, teammates, oracle=None):
        """Whole episodes [T, B, ...] starting from a zero hidden state. Returns means [T, B, 2]."""
        T, B = obs.shape[:2]
        z = self._features(obs, prev_action, teammates, oracle)  # [T, B, F]
        if not self.use_memory:
            return self.head(self.core(z))
        out, _ = self.core(z)  # fused GRU over the full episode, h0 = 0
        return self.head(out)

    def dist(self, mean):
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))


class Critic(nn.Module):
    def __init__(self, n_agents: int, use_freeze_info: bool, hidden: int = 256):
        super().__init__()
        self.use_freeze_info = use_freeze_info
        inp = n_agents * BASE_OBS_DIM + ((n_agents + 1) if use_freeze_info else 0)
        self.net = nn.Sequential(
            _layer(inp, hidden), nn.Tanh(), _layer(hidden, hidden), nn.Tanh(), _layer(hidden, 1, gain=1.0)
        )

    def forward(self, obs, privileged):
        """obs: [..., n, 16]; privileged: [..., n+1]. Returns [...] team value."""
        x = obs.flatten(-2)
        if self.use_freeze_info:
            x = torch.cat([x, privileged], dim=-1)
        return self.net(x).squeeze(-1)
