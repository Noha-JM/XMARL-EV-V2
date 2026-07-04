"""
Online Running Statistics — Welford's Numerically Stable Algorithm.

Purpose:
    Provides incremental mean and variance estimators used by both the
    ``RewardNormalizer`` (per reward component) and the ``PPOAgent``
    (observation normalisation).

Design Rationale:
    The core failure of XMARL-EV V1 was that reward components had wildly
    different numerical scales (V2G revenue in £ vs SOH delta ~1e-4).
    This module provides the normalisation primitives that V2 uses to bring
    every component to approximately N(0, 1) before weights are applied.

    Welford's single-pass algorithm (Welford, 1962) is chosen over
    two-pass or momentum-based alternatives because:
    - It is numerically stable for any sequence of values.
    - It is exact (no approximation).
    - It uses O(1) memory regardless of stream length.
    - It can be serialised and deserialised (important for checkpointing).

    Chan's parallel algorithm (Chan et al., 1979) enables efficient batch
    updates by combining statistics from batches of data.

References:
    Welford, B.P. (1962). "Note on a method for calculating corrected sums
    of squares and products." Technometrics, 4(3), 419–420.

    Chan, T.F., Golub, G.H., LeVeque, R.J. (1979). "Updating Formulae and
    a Pairwise Algorithm for Computing Sample Variances." Stanford TR.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scalar Version — used by RewardNormalizer for each reward component
# ---------------------------------------------------------------------------


class ScalarRunningMeanStd:
    """Welford online algorithm for a single scalar stream.

    Purpose:
        Track mean and variance of a scalar time-series incrementally.
        Used by ``RewardNormalizer`` to normalise each individual reward
        component to approximately N(0, 1).

    Inputs:
        epsilon: Small constant added to variance to prevent division-by-zero.
        clip_range: If set, clips normalised output to [-clip_range, +clip_range].

    Outputs:
        - ``mean``: Running mean of all observed values.
        - ``std``: Running standard deviation.
        - ``normalize(x)``: Returns (x - mean) / std, optionally clipped.

    Usage Example:
        rms = ScalarRunningMeanStd(clip_range=10.0)
        for reward_component in episode:
            rms.update(reward_component)
        z = rms.normalize(new_value)
    """

    def __init__(
        self,
        epsilon: float = 1e-8,
        clip_range: float | None = 10.0,
    ) -> None:
        self.epsilon: float = epsilon
        self.clip_range: float | None = clip_range

        # Welford accumulators
        self._mean: float = 0.0
        self._M2: float = 0.0   # Sum of squared deviations from current mean
        self._count: int = 0

        # Min/max tracking for percentile diagnostics
        self._min: float = float("inf")
        self._max: float = float("-inf")

        # Clip-hit counter: how many normalised values hit the clip boundary
        self._clip_hits: int = 0

    # ------------------------------------------------------------------ #
    # Properties                                                           #
    # ------------------------------------------------------------------ #

    @property
    def mean(self) -> float:
        """Running mean of all observed values."""
        return self._mean

    @property
    def variance(self) -> float:
        """Sample variance (unbiased estimator, Bessel's correction).

        Returns 1.0 when fewer than 2 samples have been observed to keep
        normalisation sensible during the warm-up phase.
        """
        if self._count < 2:
            return 1.0
        return self._M2 / (self._count - 1)

    @property
    def std(self) -> float:
        """Standard deviation = sqrt(variance + epsilon)."""
        return math.sqrt(self.variance + self.epsilon)

    @property
    def count(self) -> int:
        """Total number of values observed."""
        return self._count

    @property
    def raw_min(self) -> float:
        """Minimum raw value observed (float('inf') if count == 0)."""
        return self._min

    @property
    def raw_max(self) -> float:
        """Maximum raw value observed (float('-inf') if count == 0)."""
        return self._max

    @property
    def clip_hit_rate(self) -> float:
        """Fraction of normalize() calls that hit the clip boundary.

        A high clip-hit-rate (> 10%) means the normalised values are being
        clipped frequently, which indicates the clip_range may be too tight
        or the raw distribution has heavy tails.
        """
        if self._count == 0:
            return 0.0
        return self._clip_hits / self._count

    def get_extended_stats(self) -> dict[str, float]:
        """Return full diagnostic statistics for this component.

        Returns:
            Dict with keys: mean, std, variance, count, raw_min, raw_max,
            raw_range, clip_hit_rate, clip_range.
        """
        return {
            "mean": self._mean,
            "std": self.std,
            "variance": self.variance,
            "count": float(self._count),
            "raw_min": self._min if self._count > 0 else float("nan"),
            "raw_max": self._max if self._count > 0 else float("nan"),
            "raw_range": (self._max - self._min) if self._count > 0 else float("nan"),
            "clip_hit_rate": self.clip_hit_rate,
            "clip_range": self.clip_range if self.clip_range is not None else float("nan"),
        }

    # ------------------------------------------------------------------ #
    # Core Update (Welford's single-pass algorithm)                        #
    # ------------------------------------------------------------------ #

    def update(self, value: float) -> None:
        """Incorporate a new scalar observation into the running statistics.

        Implements Welford's algorithm:
            count  += 1
            delta   = value - mean
            mean   += delta / count
            delta2  = value - mean   (using updated mean)
            M2     += delta * delta2

        Also updates min/max for range diagnostics.

        Args:
            value: The new scalar value to incorporate.
        """
        self._count += 1
        delta = value - self._mean
        self._mean += delta / self._count
        delta2 = value - self._mean
        self._M2 += delta * delta2
        # Track raw value range
        if value < self._min:
            self._min = value
        if value > self._max:
            self._max = value

    def update_batch(self, values: list[float]) -> None:
        """Update statistics from a batch of values.

        Uses Chan's parallel algorithm to combine the batch statistics with
        the current running statistics in a single O(n) pass.

        Args:
            values: List of scalar values to incorporate.
        """
        if not values:
            return
        n_b = len(values)
        mean_b = sum(values) / n_b
        m2_b = sum((v - mean_b) ** 2 for v in values)

        if self._count == 0:
            self._count = n_b
            self._mean = mean_b
            self._M2 = m2_b
            return

        # Chan's parallel algorithm
        n_a = self._count
        n_total = n_a + n_b
        delta = mean_b - self._mean
        self._mean = self._mean + delta * n_b / n_total
        self._M2 = self._M2 + m2_b + (delta ** 2) * n_a * n_b / n_total
        self._count = n_total

    # ------------------------------------------------------------------ #
    # Normalisation                                                        #
    # ------------------------------------------------------------------ #

    def normalize(self, value: float) -> float:
        """Normalise a scalar value using the current running statistics.

        Returns ``(value - mean) / std``, optionally clipped to
        ``[-clip_range, +clip_range]``.  Tracks how often clipping is hit
        via the ``clip_hit_rate`` property for diagnostics.

        Args:
            value: Raw scalar value to normalise.

        Returns:
            Normalised (and optionally clipped) float.
        """
        normalised = (value - self._mean) / self.std
        if self.clip_range is not None:
            clipped = max(-self.clip_range, min(self.clip_range, normalised))
            if clipped != normalised:
                self._clip_hits += 1
            return clipped
        return normalised

    def denormalize(self, normalised_value: float) -> float:
        """Reverse the normalisation to recover the approximate raw value.

        Args:
            normalised_value: A normalised float.

        Returns:
            Approximate raw value in the original scale.
        """
        return normalised_value * self.std + self._mean

    # ------------------------------------------------------------------ #
    # Serialisation (for checkpointing)                                   #
    # ------------------------------------------------------------------ #

    def state_dict(self) -> dict[str, Any]:
        """Serialise the running statistics to a plain dict.

        Returns:
            Dictionary that can be saved with ``json.dump`` or ``torch.save``.
        """
        return {
            "mean": self._mean,
            "M2": self._M2,
            "count": self._count,
            "epsilon": self.epsilon,
            "clip_range": self.clip_range,
            "raw_min": self._min,
            "raw_max": self._max,
            "clip_hits": self._clip_hits,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore running statistics from a previously saved state dict.

        Args:
            state: Dictionary produced by ``state_dict()``.
        """
        self._mean = float(state["mean"])
        self._M2 = float(state["M2"])
        self._count = int(state["count"])
        self.epsilon = float(state["epsilon"])
        self.clip_range = (
            float(state["clip_range"]) if state["clip_range"] is not None else None
        )
        # Load new fields with safe fallbacks for checkpoints created before
        # this version (backward-compatible restore).
        self._min = float(state.get("raw_min", float("inf")))
        self._max = float(state.get("raw_max", float("-inf")))
        self._clip_hits = int(state.get("clip_hits", 0))

    def reset(self) -> None:
        """Reset all accumulators to the initial state."""
        self._mean = 0.0
        self._M2 = 0.0
        self._count = 0
        self._min = float("inf")
        self._max = float("-inf")
        self._clip_hits = 0

    def __repr__(self) -> str:
        return (
            f"ScalarRunningMeanStd("
            f"count={self._count}, mean={self._mean:.4f}, "
            f"std={self.std:.4f}, clip={self.clip_range})"
        )


# ---------------------------------------------------------------------------
# Vector Version — used by PPOAgent for observation normalisation
# ---------------------------------------------------------------------------


class RunningMeanStd:
    """Welford + Chan algorithm for a fixed-shape vector stream.

    Purpose:
        Normalise multi-dimensional observation vectors in the PPO agent.
        Tracks a separate mean and variance for each feature dimension.

    Inputs:
        shape: Shape of the input vectors (e.g., ``(20,)`` for 20 features).
        epsilon: Added to variance to prevent division-by-zero.
        clip_range: If set, normalised outputs are clipped per-feature.

    Outputs:
        - ``mean``: Running mean vector, shape ``shape``.
        - ``var``: Running variance vector, shape ``shape``.
        - ``normalize(x)``: Returns (x - mean) / sqrt(var + eps).

    Usage Example:
        rms = RunningMeanStd(shape=(20,), clip_range=10.0)
        obs_batch = np.random.randn(64, 20)
        rms.update(obs_batch)
        normalised_obs = rms.normalize(obs_batch)
    """

    def __init__(
        self,
        shape: tuple[int, ...] = (),
        epsilon: float = 1e-8,
        clip_range: float | None = 10.0,
    ) -> None:
        self.shape: tuple[int, ...] = shape
        self.epsilon: float = epsilon
        self.clip_range: float | None = clip_range

        # Welford accumulators (float64 for numerical stability)
        self._mean: np.ndarray = np.zeros(shape, dtype=np.float64)
        self._M2: np.ndarray = np.zeros(shape, dtype=np.float64)
        self._count: int = 0

    # ------------------------------------------------------------------ #
    # Properties                                                           #
    # ------------------------------------------------------------------ #

    @property
    def mean(self) -> np.ndarray:
        """Running mean vector."""
        return self._mean.copy()

    @property
    def var(self) -> np.ndarray:
        """Sample variance vector (returns ones when count < 2)."""
        if self._count < 2:
            return np.ones(self.shape, dtype=np.float64)
        return self._M2 / (self._count - 1)

    @property
    def std(self) -> np.ndarray:
        """Standard deviation vector = sqrt(var + epsilon)."""
        return np.sqrt(self.var + self.epsilon)

    @property
    def count(self) -> int:
        """Total number of individual vector samples observed."""
        return self._count

    # ------------------------------------------------------------------ #
    # Update                                                               #
    # ------------------------------------------------------------------ #

    def update(self, x: np.ndarray) -> None:
        """Update running statistics from a batch of vectors.

        Uses Chan's parallel algorithm to combine the batch statistics with
        existing statistics.  Accepts both single vectors and batches.

        Args:
            x: Array of shape ``shape`` (single sample) or
               ``(batch_size, *shape)`` (batch of samples).
        """
        x = np.asarray(x, dtype=np.float64)

        # Promote single sample to batch of 1
        if x.shape == self.shape:
            x = x[np.newaxis, ...]

        if x.ndim < len(self.shape) + 1:
            raise ValueError(
                f"Expected array with shape {self.shape} or (N, {self.shape}), "
                f"got {x.shape}"
            )

        n_b = x.shape[0]
        mean_b = np.mean(x, axis=0)
        # Population variance of the batch itself
        var_b = np.var(x, axis=0)
        m2_b = var_b * n_b

        self._update_from_moments(mean_b=mean_b, m2_b=m2_b, n_b=n_b)

    def _update_from_moments(
        self,
        mean_b: np.ndarray,
        m2_b: np.ndarray,
        n_b: int,
    ) -> None:
        """Chan's parallel algorithm: combine (mean_a, M2_a, n_a) with batch.

        Args:
            mean_b: Batch mean vector.
            m2_b:   Batch sum of squared deviations.
            n_b:    Batch size.
        """
        if self._count == 0:
            self._mean = mean_b.copy()
            self._M2 = m2_b.copy()
            self._count = n_b
            return

        n_a = self._count
        n_total = n_a + n_b
        delta = mean_b - self._mean

        self._mean = self._mean + delta * n_b / n_total
        self._M2 = self._M2 + m2_b + np.square(delta) * n_a * n_b / n_total
        self._count = n_total

    # ------------------------------------------------------------------ #
    # Normalisation                                                        #
    # ------------------------------------------------------------------ #

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Normalise a vector (or batch) using the current running statistics.

        Args:
            x: Array of shape ``shape`` or ``(batch_size, *shape)``.

        Returns:
            Normalised array of the same shape, optionally clipped.
        """
        normalised = (x - self._mean) / self.std
        if self.clip_range is not None:
            normalised = np.clip(normalised, -self.clip_range, self.clip_range)
        return normalised

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        """Reverse normalisation to recover approximate raw values.

        Args:
            x: Normalised array of shape ``shape`` or ``(batch_size, *shape)``.

        Returns:
            Array in the original scale.
        """
        return x * self.std + self._mean

    # ------------------------------------------------------------------ #
    # Serialisation                                                        #
    # ------------------------------------------------------------------ #

    def state_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict (JSON-compatible).

        Returns:
            Dictionary with mean, M2, count, epsilon, clip_range.
        """
        return {
            "mean": self._mean.tolist(),
            "M2": self._M2.tolist(),
            "count": self._count,
            "epsilon": self.epsilon,
            "clip_range": self.clip_range,
            "shape": list(self.shape),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore state from a previously saved dict.

        Args:
            state: Dictionary produced by ``state_dict()``.
        """
        self._mean = np.array(state["mean"], dtype=np.float64)
        self._M2 = np.array(state["M2"], dtype=np.float64)
        self._count = int(state["count"])
        self.epsilon = float(state["epsilon"])
        self.clip_range = (
            float(state["clip_range"]) if state["clip_range"] is not None else None
        )
        self.shape = tuple(state["shape"])

    def reset(self) -> None:
        """Reset all accumulators to initial state."""
        self._mean = np.zeros(self.shape, dtype=np.float64)
        self._M2 = np.zeros(self.shape, dtype=np.float64)
        self._count = 0

    def save(self, path: str) -> None:
        """Persist statistics to a JSON file.

        Args:
            path: File path for the JSON output.
        """
        with open(path, "w") as f:
            json.dump(self.state_dict(), f, indent=2)
        logger.debug("RunningMeanStd saved to %s", path)

    def load(self, path: str) -> None:
        """Load statistics from a JSON file.

        Args:
            path: File path of the JSON file produced by ``save()``.
        """
        with open(path) as f:
            state = json.load(f)
        self.load_state_dict(state)
        logger.debug("RunningMeanStd loaded from %s", path)

    def __repr__(self) -> str:
        return (
            f"RunningMeanStd(shape={self.shape}, count={self._count}, "
            f"mean_norm={np.linalg.norm(self._mean):.4f}, "
            f"clip={self.clip_range})"
        )
