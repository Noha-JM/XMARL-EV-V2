"""
GradientAttributor for XMARL-EV V2 — Phase 11.

Purpose:
    Computes gradient-based feature attributions for the PPO policy network.
    Provides two methods:
        - Vanilla saliency (|∇_obs log π(a|obs)|)
        - Integrated Gradients (IG, Sundararajan et al., 2017)

    Both methods produce a per-feature importance score that quantifies how
    much each observation feature influences the policy's action choice at a
    given timestep.

Why gradient attribution?
    SHAP requires the external ``shap`` library (not always installed).
    Gradient methods are built purely on PyTorch autograd and therefore work
    with zero extra dependencies.  They are also faster for per-step,
    real-time attribution.

Design Rationale:
    - GradientAttributor is stateless beyond holding a reference to the
      PolicyNetwork and a list of feature names.
    - The network is NOT modified — all computations happen on a copy of the
      input tensor with requires_grad=True.
    - Integrated Gradients uses a zero-vector baseline (natural choice for a
      normalised observation space where 0 ≈ "typical/mean" value).
    - All methods return plain numpy arrays, not tensors, so callers never
      need to manage PyTorch state.

References:
    Simonyan et al. (2013). "Deep Inside Convolutional Networks: Visualising
    Image Classification Models and Saliency Maps." arXiv:1312.6034.

    Sundararajan, M., Taly, A., & Yan, Q. (2017). "Axiomatic Attribution for
    Deep Networks." ICML 2017.

Usage Example:
    from explainability.gradient_attribution import GradientAttributor

    attributor = GradientAttributor(
        policy_network=agent.policy,
        feature_names=env.feature_names,
    )
    saliency = attributor.saliency(obs)
    ig = attributor.integrated_gradients(obs, n_steps=50)
    print(attributor.ranked_features(ig))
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
class AttributionResult:
    """Per-observation gradient attribution scores.

    Fields:
        method: Attribution method name ('saliency' or 'integrated_gradients').
        attribution: np.ndarray of shape (obs_dim,) — importance per feature.
        feature_names: Ordered list of feature names.
        obs: The original observation vector.
        ranked_indices: Feature indices sorted by |attribution| descending.
    """

    method: str
    attribution: np.ndarray
    feature_names: list[str]
    obs: np.ndarray
    ranked_indices: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.ranked_indices:
            self.ranked_indices = list(
                np.argsort(np.abs(self.attribution))[::-1].tolist()
            )

    def top_k(self, k: int = 5) -> list[tuple[str, float]]:
        """Return the top-k most important (feature_name, score) pairs.

        Args:
            k: Number of top features to return.

        Returns:
            List of (feature_name, attribution_score) sorted by |score| desc.
        """
        k = min(k, len(self.feature_names))
        return [
            (self.feature_names[i], float(self.attribution[i]))
            for i in self.ranked_indices[:k]
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "method": self.method,
            "attribution": self.attribution.tolist(),
            "feature_names": self.feature_names,
            "ranked_indices": self.ranked_indices,
            "top5": self.top_k(5),
        }


# ---------------------------------------------------------------------------
# GradientAttributor
# ---------------------------------------------------------------------------


class GradientAttributor:
    """Gradient-based feature attribution for the PPO policy network.

    Purpose:
        Compute per-feature importance scores via saliency maps and
        integrated gradients, using only PyTorch autograd.

    Inputs:
        policy_network: The PolicyNetwork (actor) from a PPOAgent.
        feature_names: Ordered list of observation feature names (from
            ``ChargingStationEnvironment.feature_names``).

    Outputs:
        AttributionResult via ``saliency()`` or ``integrated_gradients()``.

    Design Rationale:
        - Uses ``torch.no_grad()`` where possible and only enables gradients
          on the specific input tensor, minimising memory overhead.
        - The network is put back into its original training/eval mode after
          every call.
        - Scalar target is the mean of the policy's output mean actions —
          appropriate for a continuous Gaussian policy.  For discrete
          policies, the target is the log-probability of the most likely action.
    """

    def __init__(
        self,
        policy_network: Any,
        feature_names: list[str],
    ) -> None:
        """Initialise the attributor.

        Args:
            policy_network: PolicyNetwork module (torch.nn.Module).
            feature_names: Ordered observation feature names for labelling.
        """
        self._policy = policy_network
        self._feature_names = list(feature_names)
        self._device = next(policy_network.parameters()).device
        logger.info(
            "GradientAttributor initialised: obs_dim=%d, device=%s",
            len(feature_names),
            self._device,
        )

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def saliency(self, obs: np.ndarray) -> AttributionResult:
        """Compute vanilla saliency: |d(action_mean) / d(obs_i)|.

        Saliency measures how much a small perturbation in each input
        dimension would change the policy's action output.

        Args:
            obs: Observation vector, shape (obs_dim,).

        Returns:
            AttributionResult with method='saliency'.
        """
        obs_t = self._prepare_input(obs)
        obs_t.requires_grad_(True)

        was_training = self._policy.training
        self._policy.eval()

        try:
            dist = self._policy(obs_t)
            target = self._scalar_target(dist)
            target.backward()
        finally:
            self._policy.train(was_training)

        grad = obs_t.grad
        if grad is None:
            attribution = np.zeros(len(self._feature_names), dtype=np.float32)
        else:
            attribution = grad.squeeze(0).detach().cpu().numpy()
            attribution = np.abs(attribution).astype(np.float32)

        return AttributionResult(
            method="saliency",
            attribution=attribution,
            feature_names=self._feature_names,
            obs=obs.copy(),
        )

    def integrated_gradients(
        self,
        obs: np.ndarray,
        n_steps: int = 50,
        baseline: np.ndarray | None = None,
    ) -> AttributionResult:
        """Compute Integrated Gradients attribution.

        IG approximates the path integral of gradients from a baseline
        (zero-vector) to the actual input:
            IG_i = (obs_i - baseline_i) × ∫₀¹ (∂F/∂x_i)|_{x=baseline+α(obs-baseline)} dα

        Numerically approximated using n_steps Riemann steps.

        Args:
            obs: Observation vector, shape (obs_dim,).
            n_steps: Number of Riemann steps for the integral (default 50).
            baseline: Baseline observation.  Defaults to zero vector.

        Returns:
            AttributionResult with method='integrated_gradients'.
        """
        if baseline is None:
            baseline = np.zeros_like(obs, dtype=np.float32)

        obs_f = obs.astype(np.float32)
        base_f = baseline.astype(np.float32)
        delta = obs_f - base_f

        accumulated_grads = np.zeros_like(obs_f)

        was_training = self._policy.training
        self._policy.eval()

        try:
            for step in range(1, n_steps + 1):
                alpha = step / n_steps
                interpolated = base_f + alpha * delta
                inp_t = self._prepare_input(interpolated)
                inp_t.requires_grad_(True)

                dist = self._policy(inp_t)
                target = self._scalar_target(dist)
                target.backward()

                if inp_t.grad is not None:
                    grad_np = inp_t.grad.squeeze(0).detach().cpu().numpy()
                    accumulated_grads += grad_np
        finally:
            self._policy.train(was_training)

        # Scale by (obs - baseline) / n_steps  (Riemann approximation)
        attribution = delta * accumulated_grads / n_steps
        attribution = attribution.astype(np.float32)

        return AttributionResult(
            method="integrated_gradients",
            attribution=attribution,
            feature_names=self._feature_names,
            obs=obs.copy(),
        )

    def batch_saliency(self, obs_batch: np.ndarray) -> np.ndarray:
        """Compute saliency for a batch of observations.

        Args:
            obs_batch: Array of shape (N, obs_dim).

        Returns:
            Array of shape (N, obs_dim) — per-observation saliency scores.
        """
        results = []
        for obs in obs_batch:
            result = self.saliency(obs)
            results.append(result.attribution)
        return np.stack(results, axis=0)

    def mean_attribution(
        self,
        obs_batch: np.ndarray,
        method: str = "integrated_gradients",
        n_steps: int = 50,
    ) -> AttributionResult:
        """Compute mean attribution over a batch of observations.

        Useful for computing episode-level feature importance.

        Args:
            obs_batch: Array of shape (N, obs_dim).
            method: 'saliency' or 'integrated_gradients'.
            n_steps: Steps for IG (ignored for saliency).

        Returns:
            AttributionResult with mean attribution across the batch.
        """
        attributions = []
        for obs in obs_batch:
            if method == "saliency":
                r = self.saliency(obs)
            else:
                r = self.integrated_gradients(obs, n_steps=n_steps)
            attributions.append(r.attribution)

        mean_attr = np.mean(attributions, axis=0).astype(np.float32)
        return AttributionResult(
            method=f"mean_{method}",
            attribution=mean_attr,
            feature_names=self._feature_names,
            obs=obs_batch[0].copy(),
        )

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _prepare_input(self, obs: np.ndarray) -> torch.Tensor:
        """Convert a numpy observation to a batched float32 tensor.

        Args:
            obs: Shape (obs_dim,).

        Returns:
            Tensor of shape (1, obs_dim) on the policy's device.
        """
        return torch.tensor(
            obs.astype(np.float32), dtype=torch.float32, device=self._device
        ).unsqueeze(0)

    @staticmethod
    def _scalar_target(dist: Any) -> torch.Tensor:
        """Extract a scalar target from the policy's output distribution.

        For continuous (Normal) policies: target = mean of the action mean.
        For discrete (Categorical) policies: target = max logit.

        Args:
            dist: Output of PolicyNetwork.forward().

        Returns:
            Scalar tensor suitable for backward().
        """
        try:
            # Continuous policy: dist is a Normal
            return dist.mean.mean()
        except AttributeError:
            # Discrete policy: dist is Categorical
            try:
                return dist.logits.max()
            except AttributeError:
                return dist.probs.max()

    @property
    def feature_names(self) -> list[str]:
        """Ordered list of observation feature names."""
        return list(self._feature_names)

    def __repr__(self) -> str:
        return (
            f"GradientAttributor("
            f"obs_dim={len(self._feature_names)}, "
            f"device={self._device})"
        )
