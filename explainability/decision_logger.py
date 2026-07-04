"""
DecisionLogger for XMARL-EV V2 — Phase 11.

Purpose:
    Records per-step XAI artefacts (action, observation, attribution, SHAP,
    counterfactual flag) during an evaluation episode, then serialises them
    to JSON or a pandas DataFrame for post-hoc analysis and paper figures.

    Every evaluation run should automatically produce decision logs so that
    reviewers can inspect individual decisions and their explanations.

Design Rationale:
    - DecisionLogger is a pure data recorder — it has no explainability logic.
      The caller provides pre-computed attribution/SHAP results.
    - Records are stored as a list of dicts for zero-overhead serialisation.
    - The log can be exported to pandas for seaborn/matplotlib plots.
    - Memory is bounded by the episode length (max 96 steps × n_stations).

Usage Example:
    from explainability.decision_logger import DecisionLogger

    log = DecisionLogger(feature_names=env.feature_names)

    # Inside evaluation episode loop:
    log.record_step(
        episode_id=0,
        timestep=t,
        station_id=s_id,
        obs=obs,
        action=action_val,
        reward=reward_val,
        attribution=saliency_result,
        soh=info["soh"],
        buy_price=buy_price,
    )

    # After episode:
    log.end_episode(episode_id=0)
    log.save_json("results/explainability/episode_0.json")
    df = log.to_dataframe()
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step Record Dataclass
# ---------------------------------------------------------------------------


@dataclass
class StepRecord:
    """XAI record for a single environment step.

    Fields:
        episode_id: Episode index.
        timestep: Timestep within the episode.
        station_id: Station index (0 … n_stations-1).
        action: Normalised action value [-1, 1].
        reward: Total reward received at this step.
        soh: Battery state-of-health at this step.
        buy_price: Electricity buy price at this step.
        top_features: List of (feature_name, attribution_score) for top-5 features.
        attribution_method: Name of the attribution method used (or None).
        obs_summary: Dict with key observation values (SOC, remaining time, etc.).
    """

    episode_id: int
    timestep: int
    station_id: int
    action: float
    reward: float
    soh: float
    buy_price: float
    top_features: list[tuple[str, float]] = field(default_factory=list)
    attribution_method: str | None = None
    obs_summary: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "episode_id": int(self.episode_id),
            "timestep": int(self.timestep),
            "station_id": int(self.station_id),
            "action": float(self.action),
            "reward": float(self.reward),
            "soh": float(self.soh),
            "buy_price": float(self.buy_price),
            "top_features": [
                {"feature": name, "score": float(score)}
                for name, score in self.top_features
            ],
            "attribution_method": self.attribution_method,
            "obs_summary": {k: float(v) for k, v in self.obs_summary.items()},
        }


# ---------------------------------------------------------------------------
# Episode Summary Dataclass
# ---------------------------------------------------------------------------


@dataclass
class EpisodeSummary:
    """Summary statistics for one decision-logged episode.

    Fields:
        episode_id: Episode index.
        n_steps: Number of recorded steps.
        total_reward: Sum of rewards across all steps and stations.
        mean_soh: Mean SOH across all steps and stations.
        mean_action: Mean action value across all steps and stations.
        top_overall_features: Top-5 most important features (aggregated).
    """

    episode_id: int
    n_steps: int
    total_reward: float
    mean_soh: float
    mean_action: float
    top_overall_features: list[tuple[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "episode_id": int(self.episode_id),
            "n_steps": int(self.n_steps),
            "total_reward": float(self.total_reward),
            "mean_soh": float(self.mean_soh),
            "mean_action": float(self.mean_action),
            "top_overall_features": [
                {"feature": name, "score": float(score)}
                for name, score in self.top_overall_features
            ],
        }


# ---------------------------------------------------------------------------
# DecisionLogger
# ---------------------------------------------------------------------------


class DecisionLogger:
    """Records and exports per-step XAI artefacts for evaluation episodes.

    Purpose:
        Single responsibility: record, store, and export per-step decision
        explanations for post-hoc analysis.

    Inputs:
        feature_names: Ordered list of observation feature names.
        max_steps_per_episode: Maximum steps to record per episode (for memory
            safety).  Steps beyond this limit are silently dropped.

    Outputs:
        JSON log and pandas DataFrame via ``save_json()`` and ``to_dataframe()``.
    """

    def __init__(
        self,
        feature_names: list[str],
        max_steps_per_episode: int = 10_000,
    ) -> None:
        """Initialise the decision logger.

        Args:
            feature_names: Ordered observation feature names.
            max_steps_per_episode: Memory safety cap on recorded steps.
        """
        self._feature_names = list(feature_names)
        self._max_steps = max_steps_per_episode

        # All step records across all episodes
        self._all_records: list[StepRecord] = []
        # Episode summaries
        self._episode_summaries: list[EpisodeSummary] = []
        # Per-episode accumulator (reset at end_episode)
        self._current_episode_records: list[StepRecord] = []
        # Feature importance accumulator per episode
        self._current_attr_accumulator: dict[str, list[float]] = {
            name: [] for name in feature_names
        }

        logger.debug(
            "DecisionLogger initialised: obs_dim=%d, max_steps=%d",
            len(feature_names),
            max_steps_per_episode,
        )

    # ------------------------------------------------------------------ #
    # Recording                                                            #
    # ------------------------------------------------------------------ #

    def record_step(
        self,
        episode_id: int,
        timestep: int,
        station_id: int,
        obs: np.ndarray,
        action: float,
        reward: float,
        soh: float = 1.0,
        buy_price: float = 0.0,
        attribution: Any | None = None,
    ) -> None:
        """Record one decision step.

        Args:
            episode_id: Episode index.
            timestep: Step index within the episode.
            station_id: Station index.
            obs: Observation vector, shape (obs_dim,).
            action: Action value taken by the agent.
            reward: Reward received.
            soh: Battery SOH at this step (from info dict).
            buy_price: Electricity buy price at this step.
            attribution: Optional AttributionResult or SHAPResult with .top_k().
        """
        if len(self._current_episode_records) >= self._max_steps:
            return  # silently drop when cap reached

        # Extract top features from attribution result
        top_features: list[tuple[str, float]] = []
        attr_method: str | None = None
        if attribution is not None:
            try:
                top_features = attribution.top_k(5)
                attr_method = getattr(attribution, "method", None)
                # Accumulate attributions for episode-level importance
                attr_arr = getattr(attribution, "attribution",
                                   getattr(attribution, "mean_abs_shap", None))
                if attr_arr is not None and len(attr_arr) == len(self._feature_names):
                    for i, name in enumerate(self._feature_names):
                        self._current_attr_accumulator[name].append(
                            float(abs(attr_arr[i]))
                        )
            except Exception as exc:
                logger.debug("Could not extract attribution info: %s", exc)

        # Extract key obs values by name for the summary
        obs_summary = self._extract_obs_summary(obs)

        record = StepRecord(
            episode_id=episode_id,
            timestep=timestep,
            station_id=station_id,
            action=float(action),
            reward=float(reward),
            soh=float(soh),
            buy_price=float(buy_price),
            top_features=top_features,
            attribution_method=attr_method,
            obs_summary=obs_summary,
        )
        self._current_episode_records.append(record)

    def end_episode(self, episode_id: int) -> EpisodeSummary:
        """Finalise the current episode and compute a summary.

        Moves all current-episode records to the main record list and
        resets per-episode accumulators.

        Args:
            episode_id: Episode index for the summary.

        Returns:
            EpisodeSummary for the completed episode.
        """
        records = self._current_episode_records

        if not records:
            logger.warning(
                "DecisionLogger.end_episode called with 0 records "
                "(episode_id=%d).",
                episode_id,
            )
            summary = EpisodeSummary(
                episode_id=episode_id,
                n_steps=0,
                total_reward=0.0,
                mean_soh=1.0,
                mean_action=0.0,
            )
            self._episode_summaries.append(summary)
            return summary

        total_reward = sum(r.reward for r in records)
        mean_soh = float(np.mean([r.soh for r in records]))
        mean_action = float(np.mean([r.action for r in records]))

        # Top features across episode
        top_ep_features = self._episode_top_features(k=5)

        summary = EpisodeSummary(
            episode_id=episode_id,
            n_steps=len(records),
            total_reward=total_reward,
            mean_soh=mean_soh,
            mean_action=mean_action,
            top_overall_features=top_ep_features,
        )

        # Commit records and reset
        self._all_records.extend(records)
        self._episode_summaries.append(summary)
        self._current_episode_records = []
        self._current_attr_accumulator = {
            name: [] for name in self._feature_names
        }

        logger.debug(
            "Episode %d logged: %d steps, total_reward=%.3f, mean_soh=%.4f",
            episode_id,
            len(records),
            total_reward,
            mean_soh,
        )
        return summary

    # ------------------------------------------------------------------ #
    # Export                                                               #
    # ------------------------------------------------------------------ #

    def save_json(self, path: str) -> None:
        """Save all records and summaries to a JSON file.

        Args:
            path: Output file path.  Parent directories are created if needed.
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "n_episodes": len(self._episode_summaries),
            "n_records": len(self._all_records),
            "feature_names": self._feature_names,
            "episode_summaries": [s.to_dict() for s in self._episode_summaries],
            "step_records": [r.to_dict() for r in self._all_records],
        }
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        logger.info(
            "DecisionLogger saved: %s (%d records, %d episodes)",
            path,
            len(self._all_records),
            len(self._episode_summaries),
        )

    def to_dataframe(self) -> "pd.DataFrame":  # type: ignore[name-defined]
        """Export all step records as a pandas DataFrame.

        Returns:
            DataFrame with one row per recorded step.

        Raises:
            ImportError: If pandas is not installed.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas is required for DecisionLogger.to_dataframe(). "
                "Install with: pip install pandas"
            ) from exc

        if not self._all_records:
            return pd.DataFrame()

        rows = [r.to_dict() for r in self._all_records]
        # Flatten top_features into separate columns
        flat_rows = []
        for row in rows:
            flat = {k: v for k, v in row.items() if k != "top_features"}
            for rank, item in enumerate(row.get("top_features", []), start=1):
                flat[f"top_feature_{rank}"] = item["feature"]
                flat[f"top_score_{rank}"] = item["score"]
            flat_rows.append(flat)

        return pd.DataFrame(flat_rows)

    def to_episode_dataframe(self) -> "pd.DataFrame":  # type: ignore[name-defined]
        """Export episode summaries as a pandas DataFrame.

        Returns:
            DataFrame with one row per episode.

        Raises:
            ImportError: If pandas is not installed.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas required for to_episode_dataframe(). "
                "Install with: pip install pandas"
            ) from exc

        if not self._episode_summaries:
            return pd.DataFrame()

        return pd.DataFrame([s.to_dict() for s in self._episode_summaries])

    # ------------------------------------------------------------------ #
    # Queries                                                              #
    # ------------------------------------------------------------------ #

    @property
    def n_records(self) -> int:
        """Total number of committed step records."""
        return len(self._all_records)

    @property
    def n_episodes(self) -> int:
        """Number of completed episodes."""
        return len(self._episode_summaries)

    @property
    def episode_summaries(self) -> list[EpisodeSummary]:
        """List of EpisodeSummary objects."""
        return list(self._episode_summaries)

    def get_episode_records(self, episode_id: int) -> list[StepRecord]:
        """Return all step records for a specific episode.

        Args:
            episode_id: Episode index to look up.

        Returns:
            List of StepRecord objects for that episode.
        """
        return [r for r in self._all_records if r.episode_id == episode_id]

    def reset(self) -> None:
        """Clear all records and summaries."""
        self._all_records = []
        self._episode_summaries = []
        self._current_episode_records = []
        self._current_attr_accumulator = {
            name: [] for name in self._feature_names
        }
        logger.debug("DecisionLogger reset.")

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _extract_obs_summary(self, obs: np.ndarray) -> dict[str, float]:
        """Extract key observation values by name for compact logging.

        Extracts SOC, required_soc, battery_soh, and buy_price_norm if present.

        Args:
            obs: Observation vector.

        Returns:
            Dict of key feature name → value.
        """
        key_features = [
            "soc", "required_soc", "battery_soh",
            "buy_price_norm", "remaining_time_frac",
        ]
        summary: dict[str, float] = {}
        name_to_idx = {name: i for i, name in enumerate(self._feature_names)}
        for feat in key_features:
            if feat in name_to_idx:
                summary[feat] = float(obs[name_to_idx[feat]])
        return summary

    def _episode_top_features(self, k: int = 5) -> list[tuple[str, float]]:
        """Compute top-k features by mean |attribution| over the current episode.

        Args:
            k: Number of top features.

        Returns:
            List of (feature_name, mean_importance) sorted descending.
        """
        feature_means: list[tuple[str, float]] = []
        for name, scores in self._current_attr_accumulator.items():
            if scores:
                feature_means.append((name, float(np.mean(scores))))

        feature_means.sort(key=lambda x: x[1], reverse=True)
        return feature_means[:k]

    def __repr__(self) -> str:
        return (
            f"DecisionLogger("
            f"n_records={self.n_records}, "
            f"n_episodes={self.n_episodes}, "
            f"obs_dim={len(self._feature_names)})"
        )
