"""
CounterfactualExplainer for XMARL-EV V2 — Phase 11.

Purpose:
    Finds the minimal perturbation of an observation that flips the agent's
    action from charging to discharging (or vice versa), providing
    counterfactual explanations of the form:
        "If feature X had been Y instead of Z, the agent would have
         chosen to discharge rather than charge."

Counterfactual Explanation Rationale:
    Gradient attributions answer "which features matter most?" but not
    "how would I need to change the world to get a different decision?"
    Counterfactuals directly answer the second question, which is more
    intuitive for domain experts (grid operators, EV fleet managers).

Algorithm:
    Iterative feature perturbation search:
    1. Start with the original observation.
    2. For each feature (or random subset), compute gradient w.r.t. the
       action mean.
    3. Perturb the feature in the gradient direction by a small step.
    4. Re-evaluate the policy; check if the action crossed the decision
       boundary (sign flip of action_mean).
    5. Stop when the boundary is crossed or max_iterations is reached.

    This is a greedy coordinate-descent approach, not globally optimal,
    but fast and interpretable.

Design Rationale:
    - No extra libraries required (pure PyTorch).
    - The search is bounded by a maximum L2-norm perturbation to prevent
      unrealistic counterfactuals.
    - Feature perturbation directions are always clipped to the valid
      observation range [-obs_clip, +obs_clip] to stay in-distribution.

Usage Example:
    from explainability.counterfactual import CounterfactualExplainer

    explainer = CounterfactualExplainer(
        policy_network=agent.policy,
        feature_names=env.feature_names,
    )
    result = explainer.explain(obs)
    if result.found:
        print("Changed features:", result.changed_features)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result Dataclass
# ---------------------------------------------------------------------------


@dataclass
class CounterfactualResult:
    """Result of a counterfactual search.

    Fields:
        found: Whether a valid counterfactual was found.
        original_obs: The input observation.
        counterfactual_obs: The perturbed observation (or original if not found).
        original_action: Policy's action for the original observation.
        counterfactual_action: Policy's action for the counterfactual.
        changed_features: List of (feature_name, original_val, new_val) tuples.
        l2_distance: L2 norm of the perturbation.
        n_iterations: Number of iterations taken.
        feature_names: Ordered feature name list.
    """

    found: bool
    original_obs: np.ndarray
    counterfactual_obs: np.ndarray
    original_action: float
    counterfactual_action: float
    changed_features: list[tuple[str, float, float]]
    l2_distance: float
    n_iterations: int
    feature_names: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "found": self.found,
            "original_action": float(self.original_action),
            "counterfactual_action": float(self.counterfactual_action),
            "l2_distance": float(self.l2_distance),
            "n_iterations": self.n_iterations,
            "changed_features": [
                {
                    "feature": name,
                    "original": float(orig),
                    "counterfactual": float(new),
                    "delta": float(new - orig),
                }
                for name, orig, new in self.changed_features
            ],
        }


# ---------------------------------------------------------------------------
# CounterfactualExplainer
# ---------------------------------------------------------------------------


class CounterfactualExplainer:
    """Finds minimal observation perturbations that flip the agent's decision.

    Purpose:
        Produce counterfactual explanations: the smallest change to the
        observation that causes the policy to switch from charging to
        discharging (or vice versa).

    Inputs:
        policy_network: PolicyNetwork (actor) from a PPOAgent.
        feature_names: Ordered list of observation feature names.
        step_size: Step size for gradient-based perturbation (default 0.05).
        max_iterations: Maximum number of perturbation steps (default 100).
        max_l2_norm: Maximum L2 norm of the total perturbation.  Prevents
            unrealistic counterfactuals.  Default 2.0.
        obs_clip: Clip range for counterfactual observations (default 10.0).

    Outputs:
        CounterfactualResult via ``explain()``.
    """

    def __init__(
        self,
        policy_network: Any,
        feature_names: list[str],
        step_size: float = 0.05,
        max_iterations: int = 100,
        max_l2_norm: float = 2.0,
        obs_clip: float = 10.0,
    ) -> None:
        """Initialise the counterfactual explainer.

        Args:
            policy_network: PolicyNetwork module.
            feature_names: Ordered observation feature names.
            step_size: Gradient-step size for each iteration.
            max_iterations: Maximum number of gradient steps.
            max_l2_norm: Maximum allowed L2 distance from original obs.
            obs_clip: Clip range for generated counterfactuals.
        """
        self._policy = policy_network
        self._feature_names = list(feature_names)
        self._device = next(policy_network.parameters()).device
        self._step_size = step_size
        self._max_iter = max_iterations
        self._max_l2 = max_l2_norm
        self._obs_clip = obs_clip

        logger.info(
            "CounterfactualExplainer initialised: obs_dim=%d, "
            "step_size=%.3f, max_iter=%d, max_l2=%.2f",
            len(feature_names),
            step_size,
            max_iterations,
            max_l2_norm,
        )

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def explain(self, obs: np.ndarray) -> CounterfactualResult:
        """Find the minimal observation perturbation that flips the action.

        The action is considered "flipped" when the sign of the action mean
        changes (charging ↔ discharging) or when the action crosses the
        idle zone (|action| < 0.1 → |action| > 0.1).

        Args:
            obs: Original observation, shape (obs_dim,).

        Returns:
            CounterfactualResult with the found counterfactual (or the
            best approximation if no flip was achieved within max_iterations).
        """
        obs_f = obs.astype(np.float32)
        original_action = self._get_action(obs_f)

        current_obs = obs_f.copy()
        n_iter = 0
        found = False

        was_training = self._policy.training
        self._policy.eval()

        try:
            for iteration in range(self._max_iter):
                n_iter = iteration + 1

                # Check termination: did the action flip?
                current_action = self._get_action(current_obs)
                if self._action_flipped(original_action, current_action):
                    found = True
                    break

                # Compute gradient of action w.r.t. obs
                grad = self._action_gradient(current_obs)

                # Step in the direction that flips the action
                # If original action > 0 (charging), we want to DECREASE it
                # so we step in the -gradient direction
                sign = -1.0 if original_action >= 0.0 else 1.0
                perturbation = sign * self._step_size * grad

                # Apply perturbation
                candidate = current_obs + perturbation

                # Clip to valid observation range
                candidate = np.clip(candidate, -self._obs_clip, self._obs_clip)

                # Enforce max L2 norm from original
                delta = candidate - obs_f
                l2 = float(np.linalg.norm(delta))
                if l2 > self._max_l2:
                    delta = delta * (self._max_l2 / l2)
                    candidate = obs_f + delta

                current_obs = candidate

        finally:
            self._policy.train(was_training)

        counterfactual_action = self._get_action(current_obs)
        delta_vec = current_obs - obs_f
        l2_dist = float(np.linalg.norm(delta_vec))

        # Find changed features (delta above threshold)
        changed = []
        threshold = 1e-4
        for i, name in enumerate(self._feature_names):
            if abs(delta_vec[i]) > threshold:
                changed.append((name, float(obs_f[i]), float(current_obs[i])))
        # Sort by magnitude of change descending
        changed.sort(key=lambda x: abs(x[2] - x[1]), reverse=True)

        if not found:
            logger.debug(
                "CounterfactualExplainer: no flip found in %d iterations "
                "(L2=%.3f, original_action=%.3f, final_action=%.3f)",
                n_iter,
                l2_dist,
                original_action,
                counterfactual_action,
            )
        else:
            logger.debug(
                "CounterfactualExplainer: flip found in %d iterations "
                "(L2=%.3f, %.3f → %.3f, %d features changed)",
                n_iter,
                l2_dist,
                original_action,
                counterfactual_action,
                len(changed),
            )

        return CounterfactualResult(
            found=found,
            original_obs=obs_f.copy(),
            counterfactual_obs=current_obs.copy(),
            original_action=float(original_action),
            counterfactual_action=float(counterfactual_action),
            changed_features=changed,
            l2_distance=l2_dist,
            n_iterations=n_iter,
            feature_names=list(self._feature_names),
        )

    def batch_explain(
        self,
        obs_batch: np.ndarray,
    ) -> list[CounterfactualResult]:
        """Find counterfactuals for a batch of observations.

        Args:
            obs_batch: Array of shape (N, obs_dim).

        Returns:
            List of N CounterfactualResult objects.
        """
        return [self.explain(obs) for obs in obs_batch]

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _get_action(self, obs: np.ndarray) -> float:
        """Get the deterministic action mean for an observation.

        Args:
            obs: Observation, shape (obs_dim,).

        Returns:
            Scalar action value (mean of the Gaussian policy's mean).
        """
        with torch.no_grad():
            obs_t = torch.tensor(
                obs, dtype=torch.float32, device=self._device
            ).unsqueeze(0)
            dist = self._policy(obs_t)
            try:
                return float(dist.mean.squeeze().mean().cpu().item())
            except AttributeError:
                return float(dist.probs.argmax().cpu().item())

    def _action_gradient(self, obs: np.ndarray) -> np.ndarray:
        """Compute gradient of action mean w.r.t. observation.

        Args:
            obs: Observation, shape (obs_dim,).

        Returns:
            Gradient array, shape (obs_dim,).
        """
        # Create as a leaf tensor directly (not via unsqueeze) so .grad populates
        obs_flat = torch.tensor(
            obs, dtype=torch.float32, device=self._device,
            requires_grad=True,
        )
        obs_t = obs_flat.unsqueeze(0)

        dist = self._policy(obs_t)
        try:
            target = dist.mean.mean()
        except AttributeError:
            target = dist.probs.max()

        target.backward()

        if obs_flat.grad is not None:
            return obs_flat.grad.detach().cpu().numpy()
        return np.zeros_like(obs)

    @staticmethod
    def _action_flipped(original: float, current: float) -> bool:
        """Check whether the action has crossed the decision boundary.

        A flip is defined as a sign change of the action (charging → discharging
        or vice versa).  A buffer zone of ±0.05 prevents false positives from
        near-zero actions.

        Args:
            original: Original action value.
            current: Current action value after perturbation.

        Returns:
            True if a meaningful sign flip occurred.
        """
        buffer = 0.05
        original_sign = 1 if original > buffer else (-1 if original < -buffer else 0)
        current_sign = 1 if current > buffer else (-1 if current < -buffer else 0)
        return original_sign != 0 and current_sign != 0 and original_sign != current_sign

    @property
    def feature_names(self) -> list[str]:
        """Ordered observation feature names."""
        return list(self._feature_names)

    def __repr__(self) -> str:
        return (
            f"CounterfactualExplainer("
            f"obs_dim={len(self._feature_names)}, "
            f"step_size={self._step_size}, "
            f"max_iter={self._max_iter})"
        )
