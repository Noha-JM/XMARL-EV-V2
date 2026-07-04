"""
Metrics Accumulation and Summarisation for XMARL-EV V2.

Purpose:
    Provides a structured container for collecting, aggregating, and
    querying training and evaluation metrics across episodes.

Design Rationale:
    - A dedicated metrics module prevents Trainer and Evaluator from
      containing ad-hoc metric tracking logic.
    - Windowed statistics (last N episodes) give a smoother signal for
      learning curves than cumulative statistics.
    - ``EpisodeMetrics`` is a dataclass so it can be serialised to JSON
      without manual field enumeration.
    - Pandas export is provided for downstream plotting (Phase 13).

Usage Example:
    metrics = MetricsAccumulator(window_size=100)
    ep_metrics = EpisodeMetrics(
        episode_id=0,
        total_return=-12.3,
        episode_length=96,
        reward_components={"cost": -5.0, "degradation": -2.1, ...},
        mean_soh=0.97,
        soh_loss=0.003,
        ev_satisfaction_rate=0.92,
        pv_utilisation_rate=0.75,
        peak_violations=2,
    )
    metrics.record_episode(ep_metrics)
    summary = metrics.get_summary()
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Episode Metrics Dataclass
# ---------------------------------------------------------------------------


@dataclass
class EpisodeMetrics:
    """Container for metrics from a single completed episode.

    Purpose:
        Standardises the metric schema so that Trainer, Evaluator, and
        DiagnosticsLogger all produce the same structure.

    Fields:
        episode_id: Sequential episode identifier.
        total_return: Sum of all rewards across the episode.
        episode_length: Number of environment steps in the episode.
        reward_components: Dict mapping component name to its episode total.
        mean_soh: Mean battery SOH across all steps in the episode.
        soh_loss: Total SOH lost over the episode.
        ev_satisfaction_rate: Fraction of EVs that departed with SOC >= target.
        pv_utilisation_rate: Fraction of available PV energy that was used.
        peak_violations: Number of timesteps where demand exceeded threshold.
        timestamp: Wall-clock time when the episode completed (Unix epoch).
    """

    episode_id: int
    total_return: float
    episode_length: int
    reward_components: dict[str, float]
    mean_soh: float
    soh_loss: float
    ev_satisfaction_rate: float
    pv_utilisation_rate: float
    peak_violations: int
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict (JSON-compatible)."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Metrics Accumulator
# ---------------------------------------------------------------------------


class MetricsAccumulator:
    """Collects episode metrics and provides windowed and cumulative statistics.

    Purpose:
        Single location for all metric tracking so that Trainer and Evaluator
        never contain raw list/deque management.

    Inputs:
        window_size: Number of most-recent episodes used for windowed stats.

    Outputs:
        - ``get_summary()``: Dict with mean/std/min/max for all metrics.
        - ``get_latest()``: Most recent episode metrics.
        - ``to_dataframe()``: Full history as a pandas DataFrame.

    Usage Example:
        accumulator = MetricsAccumulator(window_size=100)
        accumulator.record_episode(episode_metrics)
        summary = accumulator.get_summary()
        logger.info("Mean return (last 100): %.2f", summary["mean_return"])
    """

    def __init__(self, window_size: int = 100) -> None:
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")

        self.window_size: int = window_size

        # Full episode history (unbounded)
        self._all_episodes: list[EpisodeMetrics] = []

        # Sliding windows for recent-performance statistics
        self._return_window: deque[float] = deque(maxlen=window_size)
        self._length_window: deque[int] = deque(maxlen=window_size)
        self._soh_window: deque[float] = deque(maxlen=window_size)
        self._soh_loss_window: deque[float] = deque(maxlen=window_size)
        self._satisfaction_window: deque[float] = deque(maxlen=window_size)
        self._pv_util_window: deque[float] = deque(maxlen=window_size)
        self._peak_window: deque[int] = deque(maxlen=window_size)

        # Per-component reward windows (created lazily on first episode)
        self._component_windows: dict[str, deque[float]] = {}

    # ------------------------------------------------------------------ #
    # Recording                                                            #
    # ------------------------------------------------------------------ #

    def record_episode(self, metrics: EpisodeMetrics) -> None:
        """Record metrics from a completed episode.

        Args:
            metrics: ``EpisodeMetrics`` instance for the finished episode.
        """
        self._all_episodes.append(metrics)
        self._return_window.append(metrics.total_return)
        self._length_window.append(metrics.episode_length)
        self._soh_window.append(metrics.mean_soh)
        self._soh_loss_window.append(metrics.soh_loss)
        self._satisfaction_window.append(metrics.ev_satisfaction_rate)
        self._pv_util_window.append(metrics.pv_utilisation_rate)
        self._peak_window.append(metrics.peak_violations)

        for name, value in metrics.reward_components.items():
            if name not in self._component_windows:
                self._component_windows[name] = deque(maxlen=self.window_size)
            self._component_windows[name].append(value)

        logger.debug(
            "Episode %d recorded: return=%.3f, length=%d",
            metrics.episode_id,
            metrics.total_return,
            metrics.episode_length,
        )

    # ------------------------------------------------------------------ #
    # Queries                                                              #
    # ------------------------------------------------------------------ #

    def get_summary(self) -> dict[str, Any]:
        """Return statistical summary over the sliding window.

        Returns an empty dict if no episodes have been recorded.

        Returns:
            Dict containing mean/std/min/max for returns, lengths, SOH,
            satisfaction, PV utilisation, peak violations, and per-component
            reward statistics.
        """
        if not self._all_episodes:
            logger.warning("get_summary() called with no recorded episodes.")
            return {}

        returns = list(self._return_window)
        lengths = list(self._length_window)
        soh_vals = list(self._soh_window)
        soh_loss_vals = list(self._soh_loss_window)
        sat_vals = list(self._satisfaction_window)
        pv_vals = list(self._pv_util_window)
        peak_vals = list(self._peak_window)

        summary: dict[str, Any] = {
            "n_episodes_total": len(self._all_episodes),
            "n_episodes_window": len(returns),
            # Returns
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "min_return": float(np.min(returns)),
            "max_return": float(np.max(returns)),
            # Episode length
            "mean_length": float(np.mean(lengths)),
            # Battery health
            "mean_soh": float(np.mean(soh_vals)),
            "mean_soh_loss": float(np.mean(soh_loss_vals)),
            # EV satisfaction
            "mean_ev_satisfaction": float(np.mean(sat_vals)),
            # Renewable
            "mean_pv_utilisation": float(np.mean(pv_vals)),
            # Peak
            "mean_peak_violations": float(np.mean(peak_vals)),
            # Per-component reward breakdown
            "reward_components": {
                name: {
                    "mean": float(np.mean(list(win))),
                    "std": float(np.std(list(win))),
                    "min": float(np.min(list(win))),
                    "max": float(np.max(list(win))),
                }
                for name, win in self._component_windows.items()
            },
        }
        return summary

    def get_latest(self) -> EpisodeMetrics | None:
        """Return the most recently recorded episode metrics.

        Returns:
            Most recent ``EpisodeMetrics``, or ``None`` if empty.
        """
        if not self._all_episodes:
            return None
        return self._all_episodes[-1]

    def get_episode(self, episode_id: int) -> EpisodeMetrics | None:
        """Retrieve metrics for a specific episode by ID.

        Args:
            episode_id: The episode identifier to look up.

        Returns:
            Matching ``EpisodeMetrics`` or ``None`` if not found.
        """
        for ep in self._all_episodes:
            if ep.episode_id == episode_id:
                return ep
        return None

    def get_returns(self, last_n: int | None = None) -> list[float]:
        """Return episode returns, optionally limited to the last N episodes.

        Args:
            last_n: If specified, return only the last N returns.

        Returns:
            List of total returns in chronological order.
        """
        returns = [ep.total_return for ep in self._all_episodes]
        if last_n is not None:
            returns = returns[-last_n:]
        return returns

    def best_return(self) -> float | None:
        """Return the highest total return seen across all episodes.

        Returns:
            Maximum return, or ``None`` if no episodes recorded.
        """
        if not self._all_episodes:
            return None
        return max(ep.total_return for ep in self._all_episodes)

    # ------------------------------------------------------------------ #
    # Export                                                               #
    # ------------------------------------------------------------------ #

    def to_dataframe(self) -> "pd.DataFrame":  # type: ignore[name-defined]
        """Export full episode history as a pandas DataFrame.

        Returns:
            DataFrame with one row per episode.  Reward component columns
            are prefixed with ``reward_``.

        Raises:
            ImportError: If pandas is not installed.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas is required for MetricsAccumulator.to_dataframe(). "
                "Install it with: pip install pandas"
            ) from exc

        rows = []
        for ep in self._all_episodes:
            row = {
                "episode_id": ep.episode_id,
                "total_return": ep.total_return,
                "episode_length": ep.episode_length,
                "mean_soh": ep.mean_soh,
                "soh_loss": ep.soh_loss,
                "ev_satisfaction_rate": ep.ev_satisfaction_rate,
                "pv_utilisation_rate": ep.pv_utilisation_rate,
                "peak_violations": ep.peak_violations,
                "timestamp": ep.timestamp,
            }
            for comp_name, comp_val in ep.reward_components.items():
                row[f"reward_{comp_name}"] = comp_val
            rows.append(row)

        return pd.DataFrame(rows)

    def save_csv(self, path: str) -> None:
        """Export episode history to a CSV file.

        Args:
            path: Destination CSV file path.
        """
        df = self.to_dataframe()
        df.to_csv(path, index=False)
        logger.info("Episode metrics saved to %s (%d rows)", path, len(df))

    # ------------------------------------------------------------------ #
    # Reset                                                                #
    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        """Clear all accumulated metrics.

        Typically called between train and eval phases, or when starting
        a new experiment run.
        """
        self._all_episodes.clear()
        self._return_window.clear()
        self._length_window.clear()
        self._soh_window.clear()
        self._soh_loss_window.clear()
        self._satisfaction_window.clear()
        self._pv_util_window.clear()
        self._peak_window.clear()
        self._component_windows.clear()
        logger.debug("MetricsAccumulator reset.")

    # ------------------------------------------------------------------ #
    # Magic                                                                #
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        """Return total number of recorded episodes."""
        return len(self._all_episodes)

    def __repr__(self) -> str:
        return (
            f"MetricsAccumulator("
            f"n_episodes={len(self)}, "
            f"window_size={self.window_size})"
        )
