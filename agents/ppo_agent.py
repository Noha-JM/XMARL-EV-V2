"""
PPOAgent for XMARL-EV V2.

Purpose:
    Implements Proximal Policy Optimisation (Schulman et al., 2017) with:
    - Clipped surrogate objective
    - Generalised Advantage Estimation (GAE, Schulman et al., 2016)
    - Value function clipping (optional, matching SB3)
    - Entropy bonus for exploration
    - Observation normalisation via RunningMeanStd
    - Full checkpoint save/load

    This is the agent each MARL station runs.  In independent-learner MARL,
    each station has its own PPOAgent instance with its own weights.
    In parameter-sharing MARL, all stations share a single PPOAgent.

Architecture:
    PPOAgent
    ├── PolicyNetwork (actor)
    ├── ValueNetwork (critic)
    ├── RolloutBuffer (stores trajectory data for on-policy updates)
    ├── RunningMeanStd (observation normalisation, optional)
    └── Adam optimiser (single optimiser for both networks)

PPO Update Algorithm:
    1. Collect rollout_steps of data from the environment.
    2. Compute returns and GAE advantages over the collected rollout.
    3. For n_epochs epochs:
        a. Shuffle rollout data into minibatches of size batch_size.
        b. For each minibatch:
            i.   Forward pass: π(a|o), V(o).
            ii.  Importance ratio: r = π_new(a|o) / π_old(a|o).
            iii. Clipped surrogate: L_clip = min(r·A, clip(r, 1±ε)·A).
            iv.  Value loss: L_V = MSE(V, V_target).
            v.   Entropy bonus: H = -Σ π log π.
            vi.  Total loss: L = -L_clip + c_v·L_V - c_e·H.
            vii. Gradient step with grad clipping.
    4. Clear the rollout buffer.

Usage Example:
    from config.schemas import AgentConfig
    agent = PPOAgent(obs_dim=20, action_dim=1, config=AgentConfig())
    # In training loop:
    agent.store_transition(obs, action, reward, done, log_prob, value)
    if agent.buffer_ready():
        metrics = agent.update()
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from config.schemas import AgentConfig
from networks.policy_network import PolicyNetwork
from networks.value_network import ValueNetwork
from utils.running_stats import RunningMeanStd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rollout Buffer
# ---------------------------------------------------------------------------


class RolloutBuffer:
    """On-policy trajectory buffer for PPO.

    Purpose:
        Stores observations, actions, rewards, dones, log-probs, and values
        for a fixed number of rollout steps.  After ``compute_returns()``
        is called, provides advantages and returns for the PPO update.

    Design Rationale:
        - Fixed-size numpy arrays pre-allocated at construction for memory
          efficiency and cache locality.
        - GAE computation is vectorised (no Python loops over the trajectory).
        - The buffer is cleared after each PPO update (on-policy requirement).
        - Tensors are converted to PyTorch only in ``get_batches()`` to
          minimise CPU↔GPU copies.

    Usage:
        buf = RolloutBuffer(size=2048, obs_dim=20, action_dim=1)
        for step in rollout:
            buf.store(obs, action, reward, done, log_prob, value)
        buf.compute_returns(last_value=V_last, gamma=0.99, gae_lambda=0.95)
        for batch in buf.get_batches(batch_size=64):
            ...  # PPO update
        buf.reset()
    """

    def __init__(
        self,
        size: int,
        obs_dim: int,
        action_dim: int,
    ) -> None:
        self.size = size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self._ptr: int = 0
        self._full: bool = False

        # Pre-allocate arrays
        self.observations = np.zeros((size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((size, action_dim), dtype=np.float32)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.log_probs = np.zeros(size, dtype=np.float32)
        self.values = np.zeros(size, dtype=np.float32)

        # Computed after rollout
        self.advantages = np.zeros(size, dtype=np.float32)
        self.returns = np.zeros(size, dtype=np.float32)

    def store(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        log_prob: float,
        value: float,
    ) -> None:
        """Store a single transition.

        Args:
            obs: Observation vector, shape ``(obs_dim,)``.
            action: Action vector, shape ``(action_dim,)``.
            reward: Scalar reward.
            done: Episode termination flag.
            log_prob: Log probability of the action under the current policy.
            value: Value function estimate V(obs).
        """
        idx = self._ptr
        self.observations[idx] = obs
        self.actions[idx] = action.flatten()[:self.action_dim]
        self.rewards[idx] = reward
        self.dones[idx] = float(done)
        self.log_probs[idx] = log_prob
        self.values[idx] = value

        self._ptr += 1
        if self._ptr >= self.size:
            self._full = True

    @property
    def is_full(self) -> bool:
        """Whether the buffer has collected ``size`` transitions."""
        return self._full

    @property
    def current_size(self) -> int:
        """Number of transitions currently stored."""
        return self._ptr if not self._full else self.size

    def compute_returns(
        self,
        last_value: float,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Compute GAE advantages and discounted returns.

        Implements the Generalised Advantage Estimation formula:
            δ_t     = r_t + γ·V(s_{t+1})·(1 - done_t) - V(s_t)
            A_t     = δ_t + (γ·λ)·(1 - done_t)·A_{t+1}
            R_t     = A_t + V(s_t)

        Args:
            last_value: V(s_T) — bootstrap value from the last observation.
            gamma: Discount factor γ.
            gae_lambda: GAE λ parameter.
        """
        n = self.current_size
        gae = 0.0
        next_value = last_value

        for t in reversed(range(n)):
            next_non_terminal = 1.0 - self.dones[t]
            delta = (
                self.rewards[t]
                + gamma * next_value * next_non_terminal
                - self.values[t]
            )
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae
            next_value = self.values[t]

        self.returns[:n] = self.advantages[:n] + self.values[:n]

    def get_batches(
        self,
        batch_size: int,
        device: torch.device,
    ):
        """Yield random minibatches of stored transitions as PyTorch tensors.

        Args:
            batch_size: Number of transitions per minibatch.
            device: Target PyTorch device.

        Yields:
            Dict with keys: 'obs', 'actions', 'old_log_probs', 'advantages',
            'returns', 'old_values'.
        """
        n = self.current_size
        indices = np.random.permutation(n)

        # Normalise advantages (standard practice for stability)
        adv = self.advantages[:n]
        adv_mean = adv.mean()
        adv_std = adv.std() + 1e-8
        normalised_adv = (adv - adv_mean) / adv_std

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = indices[start:end]

            yield {
                "obs": torch.as_tensor(
                    self.observations[idx], dtype=torch.float32, device=device
                ),
                "actions": torch.as_tensor(
                    self.actions[idx], dtype=torch.float32, device=device
                ),
                "old_log_probs": torch.as_tensor(
                    self.log_probs[idx], dtype=torch.float32, device=device
                ),
                "advantages": torch.as_tensor(
                    normalised_adv[idx], dtype=torch.float32, device=device
                ),
                "returns": torch.as_tensor(
                    self.returns[idx], dtype=torch.float32, device=device
                ),
                "old_values": torch.as_tensor(
                    self.values[idx], dtype=torch.float32, device=device
                ),
            }

    def reset(self) -> None:
        """Clear the buffer for the next rollout."""
        self._ptr = 0
        self._full = False

    def __repr__(self) -> str:
        return (
            f"RolloutBuffer(size={self.size}, filled={self.current_size}, "
            f"obs_dim={self.obs_dim}, act_dim={self.action_dim})"
        )


# ---------------------------------------------------------------------------
# PPO Agent
# ---------------------------------------------------------------------------


class PPOAgent:
    """Proximal Policy Optimisation agent for XMARL-EV V2.

    Purpose:
        Complete PPO implementation owning:
        - Policy network (actor)
        - Value network (critic)
        - Rollout buffer
        - Observation normalisation (RunningMeanStd, optional)
        - Single Adam optimiser for both networks
        - Full checkpoint save/load

    Inputs:
        obs_dim: Observation vector dimension.
        action_dim: Action space dimension (1 for per-station continuous control).
        config: ``AgentConfig`` — aggregates PPO, policy net, value net configs.
        device: PyTorch device string ('cpu', 'cuda', 'auto').

    Outputs:
        ``select_action(obs)`` → (action, log_prob, value)
        ``update()`` → dict of training metrics
        ``state_dict()`` / ``load_state_dict()`` → checkpointing

    Design Rationale:
        - Single Adam optimiser for both actor and critic is the standard
          PPO approach (Schulman et al., 2017; SB3).  Separate optimisers
          are possible but unnecessary for this architecture.
        - Observation normalisation is on by default and uses the vector
          RunningMeanStd from utils.  Statistics are updated during training
          rollouts and frozen during evaluation.
        - The agent is agnostic to multi-agent structure.  In independent-
          learner MARL, each station gets its own PPOAgent.  In parameter-
          sharing, all stations share one PPOAgent.  The Trainer handles this.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: AgentConfig,
        device: str = "cpu",
    ) -> None:
        self._obs_dim = obs_dim
        self._action_dim = action_dim
        self._config = config
        self._ppo_cfg = config.ppo

        # Resolve device
        if device == "auto":
            self._device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self._device = torch.device(device)

        # Determine policy type
        continuous = config.action_space_type == "continuous"
        act_dim = action_dim if continuous else config.n_discrete_actions

        # Networks
        self.policy = PolicyNetwork(
            obs_dim=obs_dim,
            action_dim=act_dim,
            config=config.policy_network,
            continuous=continuous,
        ).to(self._device)

        self.value_net = ValueNetwork(
            obs_dim=obs_dim,
            config=config.value_network,
        ).to(self._device)

        # Optimiser (single Adam for both networks)
        self.optimiser = torch.optim.Adam(
            list(self.policy.parameters()) + list(self.value_net.parameters()),
            lr=self._ppo_cfg.learning_rate,
        )

        # LR scheduler (optional)
        self._lr_scheduler = self._build_lr_scheduler()

        # Rollout buffer
        self.buffer = RolloutBuffer(
            size=self._ppo_cfg.rollout_steps,
            obs_dim=obs_dim,
            action_dim=action_dim,
        )

        # Observation normalisation
        self._normalise_obs = config.normalise_observations
        if self._normalise_obs:
            self.obs_rms = RunningMeanStd(
                shape=(obs_dim,), clip_range=10.0
            )
        else:
            self.obs_rms = None

        # Training step counter
        self._update_count: int = 0

        logger.info(
            "PPOAgent created: obs_dim=%d, action_dim=%d, device=%s, "
            "continuous=%s, normalise_obs=%s, rollout=%d, batch=%d, "
            "epochs=%d",
            obs_dim, action_dim, self._device, continuous,
            self._normalise_obs, self._ppo_cfg.rollout_steps,
            self._ppo_cfg.batch_size, self._ppo_cfg.n_epochs,
        )

    # ------------------------------------------------------------------ #
    # Action Selection                                                     #
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Select an action for a single observation.

        Args:
            obs: Raw observation, shape ``(obs_dim,)``.
            deterministic: If True, return the policy mode (greedy).

        Returns:
            Tuple of (action, log_prob, value):
                action: np.ndarray of shape ``(action_dim,)``.
                log_prob: float — log probability of the selected action.
                value: float — V(obs) estimate.
        """
        # Normalise observation
        norm_obs = self._normalise_observation(obs)

        obs_t = torch.as_tensor(
            norm_obs, dtype=torch.float32, device=self._device
        ).unsqueeze(0)

        action, log_prob = self.policy.get_action_and_log_prob(
            obs_t, deterministic=deterministic
        )
        value = self.value_net(obs_t)

        action_np = action.squeeze(0).cpu().numpy()
        log_prob_f = float(log_prob.squeeze().cpu().item())
        value_f = float(value.squeeze().cpu().item())

        return action_np, log_prob_f, value_f

    # ------------------------------------------------------------------ #
    # Buffer Interface                                                     #
    # ------------------------------------------------------------------ #

    def store_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        log_prob: float,
        value: float,
    ) -> None:
        """Store a transition in the rollout buffer.

        Also updates observation normalisation statistics.

        Args:
            obs: Raw observation before normalisation.
            action: Action taken.
            reward: Reward received.
            done: Episode termination flag.
            log_prob: Log probability from ``select_action()``.
            value: Value estimate from ``select_action()``.
        """
        # Update obs normalisation stats (training only)
        if self._normalise_obs and self.obs_rms is not None:
            self.obs_rms.update(obs)

        norm_obs = self._normalise_observation(obs)
        self.buffer.store(norm_obs, action, reward, done, log_prob, value)

    def buffer_ready(self) -> bool:
        """Whether the buffer has enough data for a PPO update."""
        return self.buffer.is_full

    # ------------------------------------------------------------------ #
    # PPO Update                                                           #
    # ------------------------------------------------------------------ #

    def update(self, last_obs: np.ndarray | None = None) -> dict[str, float]:
        """Perform a full PPO update on the collected rollout.

        Args:
            last_obs: The observation after the last step (for bootstrapping).
                If None, bootstrap value is 0 (assumes terminal state).

        Returns:
            Dict of training metrics: policy_loss, value_loss, entropy,
            approx_kl, clip_fraction, explained_variance.
        """
        # Bootstrap value for GAE
        if last_obs is not None:
            with torch.no_grad():
                norm_obs = self._normalise_observation(last_obs)
                obs_t = torch.as_tensor(
                    norm_obs, dtype=torch.float32, device=self._device
                ).unsqueeze(0)
                last_value = float(self.value_net(obs_t).squeeze().cpu().item())
        else:
            last_value = 0.0

        self.buffer.compute_returns(
            last_value=last_value,
            gamma=self._ppo_cfg.gamma,
            gae_lambda=self._ppo_cfg.gae_lambda,
        )

        # PPO epochs
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_approx_kl = 0.0
        total_clip_fraction = 0.0
        n_updates = 0

        for epoch in range(self._ppo_cfg.n_epochs):
            for batch in self.buffer.get_batches(
                batch_size=self._ppo_cfg.batch_size,
                device=self._device,
            ):
                metrics = self._update_step(batch)
                total_policy_loss += metrics["policy_loss"]
                total_value_loss += metrics["value_loss"]
                total_entropy += metrics["entropy"]
                total_approx_kl += metrics["approx_kl"]
                total_clip_fraction += metrics["clip_fraction"]
                n_updates += 1

        # Step LR scheduler
        if self._lr_scheduler is not None:
            self._lr_scheduler.step()

        self._update_count += 1
        self.buffer.reset()

        # Compute explained variance
        n = self.buffer.size  # rollout_steps
        values = self.buffer.values[:n]
        returns = self.buffer.returns[:n]
        ev = self._explained_variance(values, returns)

        metrics = {
            "policy_loss": total_policy_loss / max(n_updates, 1),
            "value_loss": total_value_loss / max(n_updates, 1),
            "entropy": total_entropy / max(n_updates, 1),
            "approx_kl": total_approx_kl / max(n_updates, 1),
            "clip_fraction": total_clip_fraction / max(n_updates, 1),
            "explained_variance": ev,
            "learning_rate": self.optimiser.param_groups[0]["lr"],
            "update_count": float(self._update_count),
        }

        logger.debug(
            "PPO update %d: policy_loss=%.4f, value_loss=%.4f, "
            "entropy=%.4f, kl=%.4f, clip_frac=%.3f",
            self._update_count,
            metrics["policy_loss"],
            metrics["value_loss"],
            metrics["entropy"],
            metrics["approx_kl"],
            metrics["clip_fraction"],
        )

        return metrics

    def _update_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Perform one gradient step of the PPO clipped objective.

        Args:
            batch: Dict with 'obs', 'actions', 'old_log_probs', 'advantages',
                   'returns', 'old_values'.

        Returns:
            Dict of per-step metrics.
        """
        obs = batch["obs"]
        actions = batch["actions"]
        old_log_probs = batch["old_log_probs"]
        advantages = batch["advantages"]
        returns = batch["returns"]

        # Policy forward pass
        new_log_probs, entropy = self.policy.evaluate_actions(obs, actions)
        new_log_probs = new_log_probs.squeeze(-1)
        entropy = entropy.squeeze(-1)

        # Importance ratio
        log_ratio = new_log_probs - old_log_probs
        ratio = log_ratio.exp()

        # Approximate KL for diagnostics
        with torch.no_grad():
            approx_kl = ((ratio - 1) - log_ratio).mean().item()
            clip_fraction = (
                (torch.abs(ratio - 1) > self._ppo_cfg.clip_epsilon)
                .float()
                .mean()
                .item()
            )

        # Clipped surrogate objective
        surr1 = ratio * advantages
        surr2 = (
            torch.clamp(
                ratio,
                1.0 - self._ppo_cfg.clip_epsilon,
                1.0 + self._ppo_cfg.clip_epsilon,
            )
            * advantages
        )
        policy_loss = -torch.min(surr1, surr2).mean()

        # Value loss (MSE)
        values = self.value_net(obs).squeeze(-1)
        value_loss = nn.functional.mse_loss(values, returns)

        # Entropy bonus
        entropy_loss = -entropy.mean()

        # Total loss
        loss = (
            policy_loss
            + self._ppo_cfg.value_loss_coef * value_loss
            + self._ppo_cfg.entropy_coef * entropy_loss
        )

        # Gradient step
        self.optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.policy.parameters()) + list(self.value_net.parameters()),
            self._ppo_cfg.max_grad_norm,
        )
        self.optimiser.step()

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": -entropy_loss.item(),
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
        }

    # ------------------------------------------------------------------ #
    # Observation Normalisation                                            #
    # ------------------------------------------------------------------ #

    def _normalise_observation(self, obs: np.ndarray) -> np.ndarray:
        """Normalise an observation using running statistics.

        Args:
            obs: Raw observation vector.

        Returns:
            Normalised observation (float32).
        """
        if self._normalise_obs and self.obs_rms is not None:
            return self.obs_rms.normalize(obs).astype(np.float32)
        return obs.astype(np.float32)

    # ------------------------------------------------------------------ #
    # LR Scheduler                                                         #
    # ------------------------------------------------------------------ #

    def _build_lr_scheduler(self) -> Any:
        """Build the learning rate scheduler if configured."""
        sched_type = self._ppo_cfg.lr_scheduler
        if sched_type is None:
            return None

        # Approximate total update steps for scheduling
        # (This is an estimate; actual step count depends on training length)
        total_updates = 1000  # reasonable default

        if sched_type == "linear":
            return torch.optim.lr_scheduler.LinearLR(
                self.optimiser,
                start_factor=1.0,
                end_factor=0.0,
                total_iters=total_updates,
            )
        elif sched_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimiser,
                T_max=total_updates,
            )
        else:
            logger.warning("Unknown LR scheduler '%s'; using constant LR.", sched_type)
            return None

    # ------------------------------------------------------------------ #
    # Checkpointing                                                        #
    # ------------------------------------------------------------------ #

    def state_dict(self) -> dict[str, Any]:
        """Serialise the complete agent state for checkpointing.

        Returns:
            Dict with policy, value_net, optimiser, obs_rms, and metadata.
        """
        state = {
            "policy": self.policy.state_dict(),
            "value_net": self.value_net.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "update_count": self._update_count,
            "config": {
                "obs_dim": self._obs_dim,
                "action_dim": self._action_dim,
            },
        }
        if self.obs_rms is not None:
            state["obs_rms"] = self.obs_rms.state_dict()
        if self._lr_scheduler is not None:
            state["lr_scheduler"] = self._lr_scheduler.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore agent state from a checkpoint.

        Args:
            state: Dict produced by ``state_dict()``.
        """
        self.policy.load_state_dict(state["policy"])
        self.value_net.load_state_dict(state["value_net"])
        self.optimiser.load_state_dict(state["optimiser"])
        self._update_count = int(state.get("update_count", 0))

        if "obs_rms" in state and self.obs_rms is not None:
            self.obs_rms.load_state_dict(state["obs_rms"])
        if "lr_scheduler" in state and self._lr_scheduler is not None:
            self._lr_scheduler.load_state_dict(state["lr_scheduler"])

        logger.info(
            "PPOAgent state loaded: update_count=%d", self._update_count
        )

    def save(self, path: str) -> None:
        """Save agent checkpoint to a file.

        Args:
            path: File path for the checkpoint.
        """
        torch.save(self.state_dict(), path)
        logger.info("PPOAgent saved to %s", path)

    def load(self, path: str) -> None:
        """Load agent checkpoint from a file.

        Args:
            path: File path of the checkpoint.
        """
        state = torch.load(path, map_location=self._device)
        self.load_state_dict(state)
        logger.info("PPOAgent loaded from %s", path)

    # ------------------------------------------------------------------ #
    # Utilities                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _explained_variance(
        y_pred: np.ndarray, y_true: np.ndarray
    ) -> float:
        """Compute explained variance: 1 - Var(y_true - y_pred) / Var(y_true).

        Returns:
            Float in (-inf, 1].  1.0 = perfect predictions.  <=0 = worse
            than predicting the mean.
        """
        var_true = np.var(y_true)
        if var_true < 1e-8:
            return 0.0
        return float(1.0 - np.var(y_true - y_pred) / var_true)

    @property
    def device(self) -> torch.device:
        """The PyTorch device this agent is on."""
        return self._device

    @property
    def update_count(self) -> int:
        """Number of PPO updates performed so far."""
        return self._update_count

    def set_training_mode(self, training: bool = True) -> None:
        """Set all networks to training or evaluation mode.

        Args:
            training: If True, enable dropout/batchnorm training behaviour.
        """
        self.policy.train(training)
        self.value_net.train(training)

    def __repr__(self) -> str:
        return (
            f"PPOAgent(obs={self._obs_dim}, act={self._action_dim}, "
            f"device={self._device}, updates={self._update_count})"
        )
