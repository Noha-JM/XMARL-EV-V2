"""
DiagnosticsLogger for XMARL-EV V2.

Purpose:
    Records per-episode reward diagnostics, computes contribution statistics,
    detects component dominance, and provides export utilities for paper-quality
    figures.

    This module exists because V1 had NO visibility into reward component
    behaviour.  Without diagnostics, it was impossible to know that V2G and
    renewable components were dominating the learning signal while degradation
    was irrelevant.  V2 makes this invisible phenomenon completely explicit.

Automatic Diagnostics per Episode:
    - Raw component values (all timesteps in the episode)
    - Normalised component values (after Welford)
    - Weighted component values (after weighting)
    - Percentage contribution of each component
    - Running means and variances of the contribution fractions
    - Reward histograms (per component)
    - Dominance warnings (logged at WARNING level if any component > threshold)

Dominance Warning Logic:
    At the end of every episode, if any single component's mean contribution
    exceeds ``dominance_warning_threshold`` (default 50%), a WARNING is logged.
    This is the automatic early-detection system that V1 lacked.

Design:
    - Receives ``RewardStep`` objects from ``RewardManager`` at each timestep.
    - Aggregates them into ``EpisodeDiagnostics`` at episode end.
    - Maintains a ``list[EpisodeDiagnostics]`` history for the full run.
    - Provides ``to_dataframe()`` for pandas/seaborn integration.
    - No plotting code here — plotting is in the experiments/ layer.

Usage Example:
    from config.schemas import RewardConfig
    from environment.diagnostics_logger import DiagnosticsLogger
    from environment.reward_manager import RewardStep

    logger_diag = DiagnosticsLogger(RewardConfig())

    # Inside environment step loop:
    logger_diag.record_step(reward_step)

    # At episode end:
    episode_summary = logger_diag.end_episode(episode_id=42)

    # After training:
    df = logger_diag.to_dataframe()
"""

from __future__ import annotations

import logging
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from config.schemas import RewardConfig
from environment.reward_normalizer import COMPONENT_NAMES
from environment.reward_manager import RewardStep

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Episode Diagnostics Dataclass
# ---------------------------------------------------------------------------


@dataclass
class EpisodeDiagnostics:
    """Complete reward diagnostics for one training episode.

    Purpose:
        Single record per episode consumed by paper-figure generators and
        online dominance detection.

    Fields:
        episode_id          : int — episode index
        n_steps             : int — number of timesteps in this episode
        total_reward_sum    : float — sum of total rewards (all steps)
        total_reward_mean   : float — mean total reward per step
        raw_means           : dict[str, float] — mean raw value per component
        raw_stds            : dict[str, float] — std raw value per component
        normalised_means    : dict[str, float] — mean normalised value
        normalised_stds     : dict[str, float] — std normalised value
        weighted_means      : dict[str, float] — mean weighted value
        weighted_stds       : dict[str, float] — std weighted value
        contribution_means  : dict[str, float] — mean fraction per component
        contribution_stds   : dict[str, float] — std fraction per component
        dominant_component  : str | None — name of the most dominant component
        dominant_fraction   : float — that component's mean contribution
        dominance_warning   : bool — True if dominant_fraction > threshold
        raw_histograms      : dict[str, list[float]] — raw values per step (for hist)
    """

    episode_id: int
    n_steps: int
    total_reward_sum: float
    total_reward_mean: float

    raw_means: dict[str, float] = field(default_factory=dict)
    raw_stds: dict[str, float] = field(default_factory=dict)
    normalised_means: dict[str, float] = field(default_factory=dict)
    normalised_stds: dict[str, float] = field(default_factory=dict)
    weighted_means: dict[str, float] = field(default_factory=dict)
    weighted_stds: dict[str, float] = field(default_factory=dict)
    contribution_means: dict[str, float] = field(default_factory=dict)
    contribution_stds: dict[str, float] = field(default_factory=dict)
    dominant_component: str | None = None
    dominant_fraction: float = 0.0
    dominance_warning: bool = False
    raw_histograms: dict[str, list[float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Flatten to a single dict for DataFrame row construction."""
        row: dict[str, Any] = {
            "episode_id": self.episode_id,
            "n_steps": self.n_steps,
            "total_reward_sum": self.total_reward_sum,
            "total_reward_mean": self.total_reward_mean,
            "dominant_component": self.dominant_component,
            "dominant_fraction": self.dominant_fraction,
            "dominance_warning": self.dominance_warning,
        }
        for name in COMPONENT_NAMES:
            row[f"raw_mean_{name}"] = self.raw_means.get(name, 0.0)
            row[f"raw_std_{name}"] = self.raw_stds.get(name, 0.0)
            row[f"normed_mean_{name}"] = self.normalised_means.get(name, 0.0)
            row[f"normed_std_{name}"] = self.normalised_stds.get(name, 0.0)
            row[f"weighted_mean_{name}"] = self.weighted_means.get(name, 0.0)
            row[f"weighted_std_{name}"] = self.weighted_stds.get(name, 0.0)
            row[f"contribution_mean_{name}"] = self.contribution_means.get(name, 0.0)
            row[f"contribution_std_{name}"] = self.contribution_stds.get(name, 0.0)
        return row


# ---------------------------------------------------------------------------
# DiagnosticsLogger
# ---------------------------------------------------------------------------


class DiagnosticsLogger:
    """Records, aggregates, and reports per-episode reward diagnostics.

    Purpose:
        Sole responsibility: observe ``RewardStep`` objects during an episode,
        aggregate statistics at episode end, detect dominance, and provide
        data export for analysis.

    Inputs:
        config: ``RewardConfig`` — for dominance_warning_threshold.

    Outputs:
        Per ``end_episode()`` call: ``EpisodeDiagnostics``.
        Via ``to_dataframe()``: pandas DataFrame over all episodes.

    Design Rationale:
        By separating diagnostics from the reward computation (in
        ``RewardManager``), both modules remain independently testable.
        The logger never modifies rewards — it only observes them.

    Usage Example:
        diag = DiagnosticsLogger(reward_config)
        for step in episode:
            diag.record_step(reward_step)
        summary = diag.end_episode(episode_id=ep)
        if summary.dominance_warning:
            print("DOMINANCE DETECTED:", summary.dominant_component)
    """

    def __init__(self, config: RewardConfig) -> None:
        self._config = config
        self._threshold: float = config.dominance_warning_threshold

        # Per-episode accumulators — reset each episode
        self._episode_steps: list[RewardStep] = []

        # Long-run history — grows across the full training run
        self._history: list[EpisodeDiagnostics] = []

        # Running totals for fast dominance statistics across all episodes
        self._lifetime_dominance_counts: dict[str, int] = {
            n: 0 for n in COMPONENT_NAMES
        }
        self._lifetime_episode_count: int = 0

        # Optional auto-save path for per-episode CSV
        # Set via set_csv_output_path() to enable automatic CSV export
        self._csv_path: str | None = None

        logger.debug(
            "DiagnosticsLogger initialised, dominance_threshold=%.2f",
            self._threshold,
        )

    # ------------------------------------------------------------------ #
    # Per-step recording                                                   #
    # ------------------------------------------------------------------ #

    def record_step(self, step: RewardStep) -> None:
        """Record one timestep's reward breakdown.

        Args:
            step: ``RewardStep`` from ``RewardManager.step()``.
        """
        self._episode_steps.append(step)

    # ------------------------------------------------------------------ #
    # Episode-end aggregation                                              #
    # ------------------------------------------------------------------ #

    def end_episode(self, episode_id: int) -> EpisodeDiagnostics:
        """Aggregate this episode's steps into an ``EpisodeDiagnostics`` record.

        Automatically:
            - Computes per-component mean/std for raw, normalised, weighted,
              and contribution fractions.
            - Detects the dominant component.
            - Emits a WARNING if dominance exceeds threshold.
            - Appends to internal history.
            - Resets per-episode buffers for the next episode.

        Args:
            episode_id: The episode index (for logging and DataFrame indexing).

        Returns:
            ``EpisodeDiagnostics`` for this episode.
        """
        steps = self._episode_steps
        n = len(steps)

        if n == 0:
            logger.warning(
                "DiagnosticsLogger.end_episode called with 0 steps "
                "(episode_id=%d). Returning empty diagnostics.",
                episode_id,
            )
            diag = EpisodeDiagnostics(
                episode_id=episode_id,
                n_steps=0,
                total_reward_sum=0.0,
                total_reward_mean=0.0,
            )
            self._history.append(diag)
            self._episode_steps = []
            return diag

        # --- Aggregate per-component lists --------------------------------
        raw_lists: dict[str, list[float]] = defaultdict(list)
        normed_lists: dict[str, list[float]] = defaultdict(list)
        weighted_lists: dict[str, list[float]] = defaultdict(list)
        contrib_lists: dict[str, list[float]] = defaultdict(list)
        total_rewards: list[float] = []

        for step in steps:
            total_rewards.append(step.total_reward)
            for name in COMPONENT_NAMES:
                raw_lists[name].append(step.raw.get(name, 0.0))
                normed_lists[name].append(step.normalised.get(name, 0.0))
                weighted_lists[name].append(step.weighted.get(name, 0.0))
                contrib_lists[name].append(step.contributions.get(name, 0.0))

        # --- Compute statistics -------------------------------------------
        def _mean_std(vals: list[float]) -> tuple[float, float]:
            if len(vals) == 0:
                return 0.0, 0.0
            m = statistics.mean(vals)
            s = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return m, s

        raw_means, raw_stds = {}, {}
        normed_means, normed_stds = {}, {}
        weighted_means, weighted_stds = {}, {}
        contrib_means, contrib_stds = {}, {}

        for name in COMPONENT_NAMES:
            raw_means[name], raw_stds[name] = _mean_std(raw_lists[name])
            normed_means[name], normed_stds[name] = _mean_std(normed_lists[name])
            weighted_means[name], weighted_stds[name] = _mean_std(weighted_lists[name])
            contrib_means[name], contrib_stds[name] = _mean_std(contrib_lists[name])

        total_sum = sum(total_rewards)
        total_mean = total_sum / n

        # --- Dominant component -------------------------------------------
        dominant = max(contrib_means, key=lambda k: contrib_means[k])
        dominant_frac = contrib_means[dominant]
        dominance_warning = dominant_frac > self._threshold

        if dominance_warning:
            logger.warning(
                "REWARD DOMINANCE DETECTED (episode %d): '%s' contributes "
                "%.1f%% of the total reward signal (threshold: %.0f%%).  "
                "Consider reviewing reward weights or normalisation statistics.",
                episode_id,
                dominant,
                dominant_frac * 100,
                self._threshold * 100,
            )
        else:
            logger.debug(
                "Episode %d: dominant component='%s' (%.1f%%) — OK",
                episode_id,
                dominant,
                dominant_frac * 100,
            )

        # --- Build diagnostics record -------------------------------------
        diag = EpisodeDiagnostics(
            episode_id=episode_id,
            n_steps=n,
            total_reward_sum=total_sum,
            total_reward_mean=total_mean,
            raw_means=raw_means,
            raw_stds=raw_stds,
            normalised_means=normed_means,
            normalised_stds=normed_stds,
            weighted_means=weighted_means,
            weighted_stds=weighted_stds,
            contribution_means=contrib_means,
            contribution_stds=contrib_stds,
            dominant_component=dominant,
            dominant_fraction=dominant_frac,
            dominance_warning=dominance_warning,
            raw_histograms={name: list(raw_lists[name]) for name in COMPONENT_NAMES},
        )

        # --- Update lifetime counters -------------------------------------
        if dominance_warning:
            self._lifetime_dominance_counts[dominant] += 1
        self._lifetime_episode_count += 1

        # --- Store and reset ----------------------------------------------
        self._history.append(diag)
        self._episode_steps = []

        # Auto-append to CSV if a path is configured
        self._append_episode_to_csv(diag)

        return diag

    # ------------------------------------------------------------------ #
    # History access                                                       #
    # ------------------------------------------------------------------ #

    @property
    def episode_count(self) -> int:
        """Number of completed episodes recorded."""
        return len(self._history)

    def get_episode(self, episode_id: int) -> EpisodeDiagnostics | None:
        """Retrieve diagnostics for a specific episode_id.

        Args:
            episode_id: The episode index to look up.

        Returns:
            ``EpisodeDiagnostics`` or None if not found.
        """
        for diag in self._history:
            if diag.episode_id == episode_id:
                return diag
        return None

    def get_latest(self) -> EpisodeDiagnostics | None:
        """Return the most recently recorded episode's diagnostics."""
        if not self._history:
            return None
        return self._history[-1]

    def get_dominance_summary(self) -> dict[str, Any]:
        """Return a summary of how often each component dominated.

        Useful for final-run reports and paper appendices.

        Returns:
            Dict with total episodes, per-component dominance counts,
            and per-component dominance rates.
        """
        total = self._lifetime_episode_count
        summary: dict[str, Any] = {
            "total_episodes": total,
            "dominance_counts": dict(self._lifetime_dominance_counts),
            "dominance_rates": {
                name: (
                    self._lifetime_dominance_counts[name] / total
                    if total > 0
                    else 0.0
                )
                for name in COMPONENT_NAMES
            },
        }
        return summary

    def get_contribution_history(self) -> dict[str, list[float]]:
        """Return per-episode contribution means for each component.

        Used for plotting contribution evolution over training.

        Returns:
            Dict mapping component name → list of mean contribution fractions,
            one float per episode.
        """
        result: dict[str, list[float]] = {name: [] for name in COMPONENT_NAMES}
        for diag in self._history:
            for name in COMPONENT_NAMES:
                result[name].append(diag.contribution_means.get(name, 0.0))
        return result

    def get_total_reward_history(self) -> list[float]:
        """Return the mean total reward per step for each episode."""
        return [d.total_reward_mean for d in self._history]

    # ------------------------------------------------------------------ #
    # Export                                                               #
    # ------------------------------------------------------------------ #

    def to_dataframe(self):  # type: ignore[return]
        """Export all episode diagnostics to a pandas DataFrame.

        Returns:
            ``pandas.DataFrame`` with one row per episode.
            Columns include per-component raw/normed/weighted/contribution
            means and stds, plus dominance info.

        Raises:
            ImportError: If pandas is not installed.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas is required for DiagnosticsLogger.to_dataframe(). "
                "Install with: pip install pandas"
            ) from exc

        if not self._history:
            return pd.DataFrame()

        rows = [diag.to_dict() for diag in self._history]
        return pd.DataFrame(rows)

    def summary_report(self) -> str:
        """Return a human-readable multi-line summary of the full training run.

        Includes:
            - Total episodes logged
            - Mean total reward over all episodes
            - Per-component mean contribution (averaged over all episodes)
            - Dominance warning counts

        Returns:
            Multi-line string suitable for logging at INFO level.
        """
        n = len(self._history)
        if n == 0:
            return "DiagnosticsLogger: no episodes recorded."

        mean_return = sum(d.total_reward_mean for d in self._history) / n

        contrib_overall: dict[str, float] = {}
        for name in COMPONENT_NAMES:
            contrib_overall[name] = (
                sum(d.contribution_means.get(name, 0.0) for d in self._history) / n
            )

        lines = [
            "=" * 60,
            f"DiagnosticsLogger Summary — {n} episodes",
            f"  Mean total reward / step : {mean_return:.4f}",
            "  Mean contribution per component:",
        ]
        for name in COMPONENT_NAMES:
            frac = contrib_overall[name]
            warn = " ⚠ DOMINANCE" if frac > self._threshold else ""
            lines.append(f"    {name:>12s}: {frac * 100:5.1f}%{warn}")

        dom = self.get_dominance_summary()
        lines.append("  Dominance warnings per component:")
        for name in COMPONENT_NAMES:
            cnt = dom["dominance_counts"][name]
            rate = dom["dominance_rates"][name]
            lines.append(f"    {name:>12s}: {cnt} episodes ({rate * 100:.1f}%)")
        lines.append("=" * 60)
        return "\n".join(lines)

    def set_csv_output_path(self, path: str) -> None:
        """Enable automatic per-episode CSV append.

        When set, every call to ``end_episode()`` will append one row to this
        CSV file containing all raw/normalised/weighted/contribution values.
        The file is created with a header on the first write.

        Args:
            path: CSV output file path.
        """
        self._csv_path = path
        logger.info(
            "DiagnosticsLogger: per-episode CSV logging enabled → %s", path
        )

    def save_episode_csv(self, path: str | None = None) -> None:
        """Write all recorded episodes to a CSV file.

        Writes all columns: episode_id, n_steps, total_reward_mean/sum,
        dominant_component, dominance_warning, and for each component:
        raw_mean/std, normed_mean/std, weighted_mean/std, contribution_mean/std.

        Args:
            path: Output CSV path.  If None, uses self._csv_path.

        Raises:
            ImportError: If pandas is not installed.
            ValueError: If no path is set and no episodes have been recorded.
        """
        target = path or self._csv_path
        if target is None:
            raise ValueError(
                "No CSV path set. Pass a path argument or call "
                "set_csv_output_path() first."
            )
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas is required for save_episode_csv(). "
                "Install with: pip install pandas"
            ) from exc

        df = self.to_dataframe()
        if df.empty:
            logger.warning("save_episode_csv: no episodes recorded, CSV not written.")
            return

        from pathlib import Path as _Path
        _Path(target).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=False)
        logger.info(
            "Diagnostics CSV saved: %s (%d rows, %d columns)",
            target, len(df), len(df.columns),
        )

    def _append_episode_to_csv(self, diag: EpisodeDiagnostics) -> None:
        """Append a single episode row to the auto-save CSV.

        Creates the file with header if it doesn't exist, otherwise appends.

        Args:
            diag: EpisodeDiagnostics for the just-completed episode.
        """
        if self._csv_path is None:
            return
        try:
            import csv
            from pathlib import Path as _Path
            row = diag.to_dict()
            p = _Path(self._csv_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            write_header = not p.exists()
            with open(p, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
        except Exception as exc:
            logger.warning(
                "DiagnosticsLogger: failed to append episode to CSV: %s", exc
            )

    def reset(self) -> None:
        """Reset all history (per-episode buffer AND long-run history).

        WARNING: Destroys all recorded diagnostics.
        The CSV output path is preserved — call set_csv_output_path(None)
        to also disable auto-CSV.
        """
        self._episode_steps = []
        self._history = []
        self._lifetime_dominance_counts = {n: 0 for n in COMPONENT_NAMES}
        self._lifetime_episode_count = 0
        # _csv_path is intentionally preserved across resets
        logger.debug("DiagnosticsLogger reset.")

    def __repr__(self) -> str:
        return (
            f"DiagnosticsLogger("
            f"episodes={self.episode_count}, "
            f"threshold={self._threshold:.2f})"
        )
