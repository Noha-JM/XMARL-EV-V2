"""
Policy Network for XMARL-EV V2.

Purpose:
    The actor network that maps observation vectors to action distributions.
    Supports both continuous (Gaussian) and discrete (Categorical) action
    spaces, controlled by ``AgentConfig.action_space_type``.

Design Rationale:
    - Orthogonal initialisation is the default (Andrychowicz et al., 2020).
      It significantly improves PPO convergence on continuous control tasks.
    - The policy head has a small initial weight scale (0.01) so that early
      actions are near-uniform — preventing premature commitment.
    - For continuous actions, log_std is a learnable parameter (state-independent)
      with configurable bounds [log_std_min, log_std_max].
    - LayerNorm is optional and off by default.  Turn it on for high-dimensional
      observation spaces where internal covariate shift is a problem.

Architecture (continuous, default):
    Input: obs (obs_dim,)
    → Linear(obs_dim, 256) → Tanh
    → Linear(256, 256) → Tanh
    → Linear(256, action_dim) → mean
    + learnable log_std parameter
    → Normal(mean, exp(log_std))

Usage Example:
    from config.schemas import NetworkConfig
    policy = PolicyNetwork(obs_dim=20, action_dim=1, config=NetworkConfig())
    obs = torch.randn(64, 20)
    dist = policy(obs)
    action = dist.sample()
    log_prob = dist.log_prob(action)
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal, Categorical

from config.schemas import NetworkConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Activation factory
# ---------------------------------------------------------------------------


_ACTIVATION_MAP: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "leaky_relu": nn.LeakyReLU,
}


def _make_activation(name: str) -> nn.Module:
    """Instantiate an activation module from its string name."""
    cls = _ACTIVATION_MAP.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown activation '{name}'. "
            f"Valid: {sorted(_ACTIVATION_MAP.keys())}"
        )
    return cls()


# ---------------------------------------------------------------------------
# Orthogonal initialisation helper
# ---------------------------------------------------------------------------


def _ortho_init(module: nn.Module, gain: float = math.sqrt(2)) -> None:
    """Apply orthogonal initialisation to a Linear layer.

    Args:
        module: A nn.Linear module.
        gain: Scaling factor for the orthogonal matrix.
    """
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ---------------------------------------------------------------------------
# Policy Network
# ---------------------------------------------------------------------------


class PolicyNetwork(nn.Module):
    """Actor network: observation → action distribution.

    Purpose:
        Computes the policy π(a|o) for PPO.  For continuous actions, outputs
        a Normal distribution parameterised by (mean, std).  For discrete
        actions, outputs a Categorical distribution.

    Inputs:
        obs_dim: Dimension of the observation vector.
        action_dim: Dimension of the action space (1 for continuous per-station).
        config: ``NetworkConfig`` — architecture hyperparameters.
        continuous: If True, use Gaussian policy; if False, Categorical.

    Outputs:
        ``forward(obs)`` → ``torch.distributions.Distribution``

    Design Rationale:
        - Separate ``policy_head`` with small init gain (0.01) ensures early
          policy outputs are near-zero (near-uniform exploration).
        - ``log_std`` is clamped to [log_std_min, log_std_max] to prevent
          both policy collapse (too small std) and excessive noise.
        - The network owns NO optimiser — that's the agent's responsibility.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: NetworkConfig,
        continuous: bool = True,
    ) -> None:
        super().__init__()
        self._obs_dim = obs_dim
        self._action_dim = action_dim
        self._continuous = continuous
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

        # Policy head
        if continuous:
            self.mean_head = nn.Linear(in_dim, action_dim)
            # State-independent log_std parameter
            self.log_std = nn.Parameter(
                torch.full((action_dim,), config.log_std_init)
            )
            self._log_std_min = config.log_std_min
            self._log_std_max = config.log_std_max
        else:
            self.logits_head = nn.Linear(in_dim, action_dim)

        # Initialisation
        if config.use_orthogonal_init:
            self.backbone.apply(lambda m: _ortho_init(m, gain=math.sqrt(2)))
            if continuous:
                _ortho_init(self.mean_head, gain=0.01)
            else:
                _ortho_init(self.logits_head, gain=0.01)

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            "PolicyNetwork created: obs_dim=%d, action_dim=%d, "
            "continuous=%s, params=%d, layers=%s",
            obs_dim, action_dim, continuous, total_params,
            config.hidden_dims,
        )

    # ------------------------------------------------------------------ #
    # Forward                                                              #
    # ------------------------------------------------------------------ #

    def forward(self, obs: torch.Tensor) -> Normal | Categorical:
        """Compute the action distribution for given observations.

        Args:
            obs: Tensor of shape ``(batch, obs_dim)`` or ``(obs_dim,)``.

        Returns:
            For continuous: ``torch.distributions.Normal(mean, std)``
            For discrete: ``torch.distributions.Categorical(logits=logits)``
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        features = self.backbone(obs)

        if self._continuous:
            mean = self.mean_head(features)
            log_std = torch.clamp(
                self.log_std, self._log_std_min, self._log_std_max
            )
            std = log_std.exp().expand_as(mean)
            return Normal(mean, std)
        else:
            logits = self.logits_head(features)
            return Categorical(logits=logits)

    # ------------------------------------------------------------------ #
    # Convenience                                                          #
    # ------------------------------------------------------------------ #

    def get_action_and_log_prob(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample an action and return its log probability.

        Args:
            obs: Observation tensor, shape ``(batch, obs_dim)``.
            deterministic: If True, return the distribution mode (no sampling).

        Returns:
            Tuple of (action, log_prob), each shape ``(batch, action_dim)``
            or ``(batch,)`` for discrete.
        """
        dist = self.forward(obs)

        if deterministic:
            if self._continuous:
                action = dist.mean
            else:
                action = dist.probs.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        if self._continuous and self._action_dim > 1:
            log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log probability and entropy of given actions.

        Used during PPO update: pass stored actions through current policy
        to compute the importance-sampling ratio and entropy bonus.

        Args:
            obs: Observation tensor, shape ``(batch, obs_dim)``.
            actions: Action tensor, shape ``(batch, action_dim)``.

        Returns:
            Tuple of (log_prob, entropy):
                log_prob: shape ``(batch, 1)`` for continuous, ``(batch,)`` for discrete.
                entropy: shape ``(batch, 1)`` for continuous, ``(batch,)`` for discrete.
        """
        dist = self.forward(obs)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()

        if self._continuous and self._action_dim > 1:
            log_prob = log_prob.sum(dim=-1, keepdim=True)
            entropy = entropy.sum(dim=-1, keepdim=True)

        return log_prob, entropy

    @property
    def is_continuous(self) -> bool:
        """Whether this policy uses continuous (Gaussian) actions."""
        return self._continuous

    def __repr__(self) -> str:
        return (
            f"PolicyNetwork(obs={self._obs_dim}, act={self._action_dim}, "
            f"continuous={self._continuous}, "
            f"layers={self._config.hidden_dims})"
        )
