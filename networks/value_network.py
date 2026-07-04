"""
Value Network for XMARL-EV V2.

Purpose:
    The critic network that maps observation vectors to scalar state-value
    estimates V(o).  Used by PPO for advantage estimation (GAE) and the
    value-function loss term.

Design Rationale:
    - Architecture mirrors the policy network backbone (same hidden_dims,
      activation, LayerNorm settings) but has a completely independent set
      of weights.  Sharing weights between actor and critic is deliberately
      avoided because shared representations can introduce gradient
      interference between the policy and value objectives.
    - The value head uses a gain of 1.0 for orthogonal init (not 0.01 like
      the policy head) so that value predictions start with meaningful
      variance rather than collapsing to zero.
    - The output is a single unbounded scalar — no activation on the output.
      PPO's value loss will drive it toward the true V(s).

Architecture (default):
    Input: obs (obs_dim,)
    → Linear(obs_dim, 256) → Tanh
    → Linear(256, 256) → Tanh
    → Linear(256, 1) → V(s)

Usage Example:
    from config.schemas import NetworkConfig
    value_net = ValueNetwork(obs_dim=20, config=NetworkConfig())
    obs = torch.randn(64, 20)
    values = value_net(obs)   # shape (64, 1)
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn

from config.schemas import NetworkConfig
from networks.policy_network import _make_activation, _ortho_init

logger = logging.getLogger(__name__)


class ValueNetwork(nn.Module):
    """Critic network: observation → scalar state value V(o).

    Purpose:
        Estimates the expected discounted return from a given observation.
        PPO uses this estimate for:
        1. Computing GAE advantages (A = R + γV(s') - V(s) + ...).
        2. The value function loss: L_V = MSE(V_pred, V_target).

    Inputs:
        obs_dim: Dimension of the observation vector.
        config: ``NetworkConfig`` — architecture hyperparameters.

    Outputs:
        ``forward(obs)`` → Tensor of shape ``(batch, 1)`` — value estimates.

    Design Rationale:
        - Independent weights from the policy (no shared backbone).
        - Value head gain = 1.0 (standard for value networks).
        - Output is unbounded — the value function can take any real value.
    """

    def __init__(
        self,
        obs_dim: int,
        config: NetworkConfig,
    ) -> None:
        super().__init__()
        self._obs_dim = obs_dim
        self._config = config

        # Build hidden layers
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h_dim in config.hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            if config.use_layer_norm:
                layers.append(nn.LayerNorm(h_dim))
            layers.append(_make_activation(config.activation))
            in_dim = h_dim

        self.backbone = nn.Sequential(*layers)

        # Value head — single scalar output
        self.value_head = nn.Linear(in_dim, 1)

        # Initialisation
        if config.use_orthogonal_init:
            self.backbone.apply(lambda m: _ortho_init(m, gain=math.sqrt(2)))
            _ortho_init(self.value_head, gain=1.0)

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            "ValueNetwork created: obs_dim=%d, params=%d, layers=%s",
            obs_dim, total_params, config.hidden_dims,
        )

    # ------------------------------------------------------------------ #
    # Forward                                                              #
    # ------------------------------------------------------------------ #

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute state value estimates.

        Args:
            obs: Tensor of shape ``(batch, obs_dim)`` or ``(obs_dim,)``.

        Returns:
            Tensor of shape ``(batch, 1)`` — value estimates.
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        features = self.backbone(obs)
        return self.value_head(features)

    def __repr__(self) -> str:
        return (
            f"ValueNetwork(obs={self._obs_dim}, "
            f"layers={self._config.hidden_dims})"
        )
