"""
FeatureImportanceAggregator for XMARL-EV V2 — Phase 11.

Purpose:
    Aggregates per-step gradient attributions (and optionally SHAP values)
    over an entire evaluation episode into a single ranked feature importance
    vector.  Designed to be the primary XAI artefact attached to every
    evaluation run, enabling paper-quality feature importance bar plots.

Design Rationale:
    - FeatureImportanceAggregator is stateful: it accumulates attributions
      step by step and finalises them at episode end.
    - It supports multiple attribution sources (gradient saliency, IG, SHAP)
      and can combine them via a simple mean.
    - The "importance score" reported is the mean |attribution| over all steps
      and all stations — consistent with standard SHAP summary plots.
    - Separate importance vectors are maintained per feature group
      (time, EV state, prices, power, PV, BESS, degradation) so that
      the paper can report group-level contributions.

Usage Example:
    from explainability.feature_importance import FeatureImportanceAggregator

    agg = FeatureImportanceAggregator(feature_names=env.feature_names)
    # Inside eval episode loop:
    agg.record(attribution_result)
    # At episode end:
    importance = agg.finalise()
    print(importance.top_k(10))
    agg.reset()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# Feature group definitions (prefix-based matching)
_FEATURE_GROUPS: dict[str, list[str]] = {
    "time": ["time_sin", "time_cos", "time_frac"],
    "ev_state": ["soc", "required_soc", "soc_deficit", "remaining_time_frac",
                 "prev_action", "prev_reward"],
    "prices": ["buy_price_norm", "sell_price_norm"],
    "power": ["charging_power_norm", "discharging_power_norm"],
    "pv": ["pv_generation_frac"],
    "bess": ["bess_soc"],
    "degradation": ["battery_soh", "battery_soh_deficit",
                    "battery_soh_loss_episode", "battery_degradation_rate",
                    "battery_eol_proximity", "battery_cycle_fraction"],
}


# ---------------------------------------------------------------------------
# Result Dataclass
# ---------------------------------------------------------------------------


@dataclass
class FeatureImportanceResult:
    """Aggregated feature importance over an episode.

    Fields:
        importance: np.ndarray of shape (obs_dim,) — mean |attribution|.
        feature_names: Ordered list of feature names.
        ranked_indices: Feature indices sorted by importance descending.
        group_importance: Dict mapping group name → mean group importance.
        n_steps: Number of steps aggregated.
        attribution_source: Name of the attribution method used.
    """

    importance: np.ndarray
    feature_names: list[str]
    ranked_indices: list[int]
    group_importance: dict[str, float]
    n_steps: int
    attribution_source: str

    def top_k(self, k: int = 10) -> list[tuple[str, float]]:
        """Return the top-k (feature_name, importance) pairs.

        Args:
            k: Number of top features.

        Returns:
            List of (name, score) sorted by importance descending.
        """
        k = min(k, len(self.feature_names))
        return [
            (self.feature_names[i], float(self.importance[i]))
            for i in self.ranked_indices[:k]
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "attribution_source": self.attribution_source,
            "n_steps": self.n_steps,
            "importance": self.importance.tolist(),
            "feature_names": self.feature_names,
            "ranked_indices": self.ranked_indices,
            "group_importance": {
                k: float(v) for k, v in self.group_importance.items()
            },
            "top10": self.top_k(10),
        }

    def degradation_rank(self) -> int:
        """Return the rank (1-indexed) of the top degradation feature.

        Returns:
            1-indexed rank of the highest-ranked degradation feature,
            or -1 if no degradation features are present.
        """
        deg_names = _FEATURE_GROUPS.get("degradation", [])
        for rank, idx in enumerate(self.ranked_indices, start=1):
            if self.feature_names[idx] in deg_names:
                return rank
        return -1


# ---------------------------------------------------------------------------
# FeatureImportanceAggregator
# ---------------------------------------------------------------------------


class FeatureImportanceAggregator:
    """Accumulates per-step attributions and produces episode-level importance.

    Purpose:
        Sole responsibility: aggregate attribution arrays from multiple steps
        into a single representative feature importance ranking.

    Inputs:
        feature_names: Ordered list of observation feature names.
        attribution_source: Label for the attribution method being recorded.

    Outputs:
        FeatureImportanceResult via ``finalise()``.

    Design Rationale:
        - ``record()`` accepts any attribution array of shape (obs_dim,),
          making it compatible with outputs from GradientAttributor,
          SHAPExplainer, and any future attribution method.
        - Importance = mean(|attribution|) over all recorded steps.
        - Group importance is computed by averaging feature importances
          within each predefined feature group.
    """

    def __init__(
        self,
        feature_names: list[str],
        attribution_source: str = "gradient",
    ) -> None:
        """Initialise the aggregator.

        Args:
            feature_names: Ordered observation feature names.
            attribution_source: Label for the attribution method.
        """
        self._feature_names = list(feature_names)
        self._obs_dim = len(feature_names)
        self._source = attribution_source

        # Accumulators — reset between episodes
        self._accumulated: list[np.ndarray] = []

        logger.debug(
            "FeatureImportanceAggregator initialised: obs_dim=%d, source=%s",
            self._obs_dim,
            attribution_source,
        )

    # ------------------------------------------------------------------ #
    # Recording                                                            #
    # ------------------------------------------------------------------ #

    def record(self, attribution: np.ndarray) -> None:
        """Record one step's attribution array.

        Accepts the raw attribution (signed or unsigned; will take |·| during
        finalisation).

        Args:
            attribution: Array of shape (obs_dim,).
        """
        if attribution.shape != (self._obs_dim,):
            raise ValueError(
                f"Expected attribution shape ({self._obs_dim},), "
                f"got {attribution.shape}"
            )
        self._accumulated.append(attribution.astype(np.float32).copy())

    def record_from_result(self, result: Any) -> None:
        """Record attribution from an AttributionResult or SHAPResult.

        Args:
            result: Object with an ``.attribution`` or ``.mean_abs_shap``
                attribute of shape (obs_dim,).
        """
        if hasattr(result, "attribution"):
            self.record(result.attribution)
        elif hasattr(result, "mean_abs_shap"):
            self.record(result.mean_abs_shap)
        else:
            raise ValueError(
                f"Cannot extract attribution from result of type "
                f"{type(result).__name__}.  Expected .attribution or "
                f".mean_abs_shap attribute."
            )

    # ------------------------------------------------------------------ #
    # Finalisation                                                         #
    # ------------------------------------------------------------------ #

    def finalise(self) -> FeatureImportanceResult:
        """Aggregate all recorded attributions into a final importance ranking.

        Returns:
            FeatureImportanceResult with sorted importance scores.

        Raises:
            RuntimeError: If no attributions have been recorded.
        """
        if not self._accumulated:
            raise RuntimeError(
                "FeatureImportanceAggregator.finalise() called with no recorded "
                "attributions.  Call record() at least once first."
            )

        # Mean of absolute attributions across all steps
        stacked = np.stack(self._accumulated, axis=0)  # (N, obs_dim)
        importance = np.mean(np.abs(stacked), axis=0).astype(np.float32)

        # Rank features by importance descending
        ranked = list(np.argsort(importance)[::-1].tolist())

        # Compute group importance
        group_imp = self._compute_group_importance(importance)

        result = FeatureImportanceResult(
            importance=importance,
            feature_names=self._feature_names,
            ranked_indices=ranked,
            group_importance=group_imp,
            n_steps=len(self._accumulated),
            attribution_source=self._source,
        )

        logger.debug(
            "FeatureImportanceAggregator finalised: %d steps, "
            "top feature: %s (%.4f)",
            result.n_steps,
            result.feature_names[result.ranked_indices[0]],
            float(result.importance[result.ranked_indices[0]]),
        )
        return result

    def reset(self) -> None:
        """Clear all accumulated attributions for the next episode."""
        self._accumulated = []

    # ------------------------------------------------------------------ #
    # Utilities                                                            #
    # ------------------------------------------------------------------ #

    def _compute_group_importance(
        self,
        importance: np.ndarray,
    ) -> dict[str, float]:
        """Compute mean importance per feature group.

        Args:
            importance: Per-feature importance array, shape (obs_dim,).

        Returns:
            Dict mapping group name → mean importance within the group.
            Features not in any group are assigned to 'other'.
        """
        name_to_idx = {name: i for i, name in enumerate(self._feature_names)}
        group_scores: dict[str, list[float]] = {g: [] for g in _FEATURE_GROUPS}
        group_scores["other"] = []

        for name, idx in name_to_idx.items():
            assigned = False
            for group, group_features in _FEATURE_GROUPS.items():
                if name in group_features:
                    group_scores[group].append(float(importance[idx]))
                    assigned = True
                    break
            if not assigned:
                group_scores["other"].append(float(importance[idx]))

        return {
            group: float(np.mean(scores)) if scores else 0.0
            for group, scores in group_scores.items()
        }

    @property
    def n_steps_recorded(self) -> int:
        """Number of attribution steps recorded so far."""
        return len(self._accumulated)

    @property
    def feature_names(self) -> list[str]:
        """Ordered observation feature names."""
        return list(self._feature_names)

    def __repr__(self) -> str:
        return (
            f"FeatureImportanceAggregator("
            f"obs_dim={self._obs_dim}, "
            f"n_recorded={self.n_steps_recorded}, "
            f"source={self._source!r})"
        )
