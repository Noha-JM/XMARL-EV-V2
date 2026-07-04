"""
SHAPExplainer for XMARL-EV V2 — Phase 11.

Purpose:
    Computes SHAP (SHapley Additive exPlanations) values for the PPO policy
    network using the ``shap`` library's GradientExplainer.

    SHAP provides game-theoretic feature attributions that satisfy desirable
    mathematical properties (efficiency, symmetry, dummy, linearity).  This
    makes SHAP values more principled than vanilla saliency for publication-
    quality explainability.

    This module gracefully degrades if the ``shap`` library is not installed:
    ``SHAPExplainer.shap_available`` returns False and ``explain()`` raises
    a clear ImportError with install instructions.

Design Rationale:
    - ``shap.GradientExplainer`` works with arbitrary ``torch.nn.Module``
      objects and does not require TensorFlow.
    - We wrap the policy inside a thin ``_PolicyScalarWrapper(nn.Module)``
      that maps obs → scalar (N, 1), which is what GradientExplainer needs.
    - A background dataset (sample of recent observations) is required by
      GradientExplainer to estimate expected values.
    - If ``shap`` is unavailable, ``explain()`` raises ImportError.
    - All SHAP values are returned as numpy arrays.

References:
    Lundberg, S. M., & Lee, S. I. (2017). "A Unified Approach to
    Interpreting Model Predictions." NeurIPS 2017.

Usage Example:
    from explainability.shap_explainer import SHAPExplainer

    explainer = SHAPExplainer(
        policy_network=agent.policy,
        feature_names=env.feature_names,
        background_obs=background_array,   # shape (N, obs_dim)
    )
    result = explainer.explain(obs_batch)  # shape (M, obs_dim)
    print(result.mean_abs_shap)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Try to import shap — if unavailable, record but don't fail at import time
try:
    import shap as _shap_lib  # type: ignore[import]
    _SHAP_AVAILABLE = True
except ImportError:
    _shap_lib = None  # type: ignore[assignment]
    _SHAP_AVAILABLE = False
    logger.debug(
        "shap library not installed.  SHAPExplainer.explain() will raise "
        "ImportError.  Install with: pip install shap"
    )


# ---------------------------------------------------------------------------
# Internal wrapper: policy → scalar nn.Module for SHAP GradientExplainer
# ---------------------------------------------------------------------------


class _PolicyScalarWrapper(nn.Module):
    """Thin nn.Module that maps observations to a scalar action mean.

    Purpose:
        SHAP GradientExplainer requires a ``torch.nn.Module`` with a single
        scalar output per sample — shape (N, 1).  This wrapper adapts the
        PolicyNetwork to that interface.

    Design Rationale:
        Uses backbone + mean_head directly when available (continuous policy)
        so that gradients flow cleanly through the linear layers without
        passing through the distribution sampling step.
    """

    def __init__(self, policy: Any) -> None:
        super().__init__()
        # Store as a submodule so GradientExplainer can walk parameters
        if isinstance(policy, nn.Module):
            self._policy: nn.Module = policy
        else:
            raise TypeError(
                f"policy must be a torch.nn.Module, got {type(policy)}"
            )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass — returns shape (N, 1).

        Args:
            obs: Tensor of shape (N, obs_dim).

        Returns:
            Scalar output tensor of shape (N, 1).
        """
        if hasattr(self._policy, "backbone") and hasattr(self._policy, "mean_head"):
            # Continuous policy: bypass distribution, use deterministic head
            features = self._policy.backbone(obs)
            mean = self._policy.mean_head(features)
            return mean.mean(dim=-1, keepdim=True)   # (N, 1)
        else:
            # Fallback: use full policy forward
            dist = self._policy(obs)
            try:
                return dist.mean.mean(dim=-1, keepdim=True)
            except AttributeError:
                return dist.probs.max(dim=-1, keepdim=True)[0]


# ---------------------------------------------------------------------------
# Result Dataclass
# ---------------------------------------------------------------------------


@dataclass
class SHAPResult:
    """SHAP attribution values for a batch of observations.

    Fields:
        shap_values: np.ndarray of shape (N, obs_dim) — per-sample SHAP values.
        feature_names: Ordered list of feature names.
        mean_abs_shap: np.ndarray of shape (obs_dim,) — |SHAP| mean over samples.
        ranked_indices: Feature indices sorted by mean_abs_shap descending.
        n_samples: Number of observations explained.
    """

    shap_values: np.ndarray
    feature_names: list[str]
    mean_abs_shap: np.ndarray
    ranked_indices: list[int] = field(default_factory=list)
    n_samples: int = 0

    def __post_init__(self) -> None:
        if self.n_samples == 0:
            self.n_samples = len(self.shap_values)
        if not self.ranked_indices:
            self.ranked_indices = list(
                np.argsort(self.mean_abs_shap)[::-1].tolist()
            )

    def top_k(self, k: int = 5) -> list[tuple[str, float]]:
        """Return the top-k most important (feature_name, mean_|SHAP|) pairs.

        Args:
            k: Number of top features.

        Returns:
            List of (feature_name, mean_abs_shap) sorted descending.
        """
        k = min(k, len(self.feature_names))
        return [
            (self.feature_names[i], float(self.mean_abs_shap[i]))
            for i in self.ranked_indices[:k]
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict (no raw shap_values array)."""
        return {
            "n_samples": self.n_samples,
            "feature_names": self.feature_names,
            "mean_abs_shap": self.mean_abs_shap.tolist(),
            "ranked_indices": self.ranked_indices,
            "top5": self.top_k(5),
        }


# ---------------------------------------------------------------------------
# SHAPExplainer
# ---------------------------------------------------------------------------


class SHAPExplainer:
    """SHAP-based feature attribution for the PPO policy network.

    Purpose:
        Wraps ``shap.GradientExplainer`` to compute Shapley values for the
        policy network.  Falls back gracefully if shap is not installed.

    Inputs:
        policy_network: The PolicyNetwork (actor) from a PPOAgent.
        feature_names: Ordered list of observation feature names.
        background_obs: np.ndarray of shape (N, obs_dim) — background
            observations used by GradientExplainer to estimate expected
            values.  Typically the last 50–200 observations from training.
            Defaults to a zero-vector background of size 1.

    Outputs:
        SHAPResult via ``explain()``.

    Design Rationale:
        - Uses ``_PolicyScalarWrapper`` (a proper nn.Module) so that
          GradientExplainer can walk its parameters correctly.
        - The GradientExplainer is lazy-initialised on the first ``explain()``
          call so that updating the background is cheap.
        - If shap is not installed, all methods degrade gracefully.
    """

    def __init__(
        self,
        policy_network: Any,
        feature_names: list[str],
        background_obs: np.ndarray | None = None,
    ) -> None:
        """Initialise the SHAP explainer.

        Args:
            policy_network: PolicyNetwork module (torch.nn.Module).
            feature_names: Ordered observation feature names.
            background_obs: Background dataset, shape (N, obs_dim).
                If None, a zero-vector background of size 1 is used.
        """
        self._policy = policy_network
        self._feature_names = list(feature_names)
        self._device = next(policy_network.parameters()).device
        self._obs_dim = len(feature_names)

        if background_obs is None:
            self._background = np.zeros(
                (1, self._obs_dim), dtype=np.float32
            )
        else:
            self._background = background_obs.astype(np.float32)

        # Lazy-initialised on first explain() call
        self._explainer: Any = None

        logger.info(
            "SHAPExplainer initialised: obs_dim=%d, "
            "background_size=%d, shap_available=%s",
            self._obs_dim,
            len(self._background),
            _SHAP_AVAILABLE,
        )

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def explain(self, obs_batch: np.ndarray) -> SHAPResult:
        """Compute SHAP values for a batch of observations.

        Args:
            obs_batch: Array of shape (N, obs_dim).

        Returns:
            SHAPResult with per-sample SHAP values and aggregated statistics.

        Raises:
            ImportError: If the ``shap`` library is not installed.
        """
        if not _SHAP_AVAILABLE:
            raise ImportError(
                "The 'shap' library is required for SHAPExplainer.explain(). "
                "Install it with: pip install shap>=0.44.0"
            )

        obs_f = obs_batch.astype(np.float32)

        # Build the nn.Module wrapper — must be constructed fresh or lazy
        if self._explainer is None:
            wrapper = _PolicyScalarWrapper(self._policy)
            wrapper.eval()
            bg_tensor = torch.tensor(
                self._background, dtype=torch.float32, device=self._device
            )
            self._explainer = _shap_lib.GradientExplainer(wrapper, bg_tensor)

        obs_tensor = torch.tensor(
            obs_f, dtype=torch.float32, device=self._device
        )

        # Compute SHAP values — GradientExplainer returns list or ndarray
        shap_vals = self._explainer.shap_values(obs_tensor)

        # Normalise to (N, obs_dim) float32 numpy array.
        # GradientExplainer with a single-output model (N,1) returns shape
        # (N, obs_dim, 1) — squeeze the trailing dimension.
        if isinstance(shap_vals, list):
            shap_array = np.array(shap_vals[0], dtype=np.float32)
        else:
            shap_array = np.array(shap_vals, dtype=np.float32)

        # Drop any trailing size-1 dimensions until we reach (N, obs_dim)
        while shap_array.ndim > 2 and shap_array.shape[-1] == 1:
            shap_array = shap_array.squeeze(-1)

        if shap_array.ndim == 1:
            shap_array = shap_array[np.newaxis, :]

        mean_abs = np.mean(np.abs(shap_array), axis=0).astype(np.float32)

        return SHAPResult(
            shap_values=shap_array,
            feature_names=self._feature_names,
            mean_abs_shap=mean_abs,
            n_samples=len(obs_f),
        )

    def update_background(self, new_background: np.ndarray) -> None:
        """Replace the background dataset and reset the lazy explainer.

        Args:
            new_background: New background array, shape (N, obs_dim).
        """
        self._background = new_background.astype(np.float32)
        self._explainer = None  # force re-initialisation on next explain()
        logger.debug(
            "SHAPExplainer background updated: size=%d", len(new_background)
        )

    @property
    def shap_available(self) -> bool:
        """Whether the shap library is installed."""
        return _SHAP_AVAILABLE

    @property
    def feature_names(self) -> list[str]:
        """Ordered observation feature names."""
        return list(self._feature_names)

    @property
    def background_size(self) -> int:
        """Number of background samples."""
        return len(self._background)

    def __repr__(self) -> str:
        return (
            f"SHAPExplainer("
            f"obs_dim={self._obs_dim}, "
            f"background={self.background_size}, "
            f"shap_available={_SHAP_AVAILABLE})"
        )
