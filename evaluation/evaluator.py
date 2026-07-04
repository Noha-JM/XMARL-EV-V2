"""
Evaluator for XMARL-EV V2 — Phase 10.

Purpose:
    Loads a trained PPO checkpoint (or uses an untrained agent for baseline
    comparisons) and runs deterministic evaluation episodes.  Collects
    EpisodeMetrics per episode and aggregates them into an EvaluationResult.

Design Rationale:
    - Uses a separate ChargingStationEnvironment instance from the training
      env so that reward normaliser statistics are NOT contaminated.
    - Agents run with deterministic=True (no exploration noise).
    - RewardManager state is restored from the checkpoint's
      reward_normalizer.json so that the normaliser is correctly initialised.
    - The class has exactly ONE responsibility: orchestrate evaluation runs.

Usage Example:
    from config.schemas import XMARLConfig
    from evaluation.evaluator import Evaluator

    config = XMARLConfig()
    evaluator = Evaluator(config, checkpoint_path="results/checkpoints/baseline/best")
    result = evaluator.evaluate(n_episodes=10, seed=0)
    print(result.mean_return)
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np

from config.schemas import XMARLConfig
from environment.charging_station_env import ChargingStationEnvironment
from agents.ppo_agent import PPOAgent
from training.checkpointer import Checkpointer
from utils.metrics import MetricsAccumulator, EpisodeMetrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# EvaluationResult Dataclass
# ---------------------------------------------------------------------------


@dataclass
class EvaluationResult:
    """Container for all statistics from a completed evaluation run.

    Purpose:
        Serialisable, JSON-compatible summary of an evaluation run.
        Designed to be produced by Evaluator and consumed by ComparisonRunner,
        plots, and paper tables.

    Fields:
        n_episodes: Number of evaluation episodes run.
        mean_return: Mean total return across episodes.
        std_return: Standard deviation of returns.
        min_return: Minimum episode return.
        max_return: Maximum episode return.
        mean_soh: Mean battery state-of-health across all episodes.
        mean_soh_loss: Mean SOH loss per episode.
        mean_ev_satisfaction_rate: Fraction of EVs meeting SOC target on departure.
        mean_pv_utilisation_rate: Fraction of available PV energy used.
        mean_peak_violations: Mean count of peak-demand violation steps.
        reward_component_means: Mean weighted reward component value per component.
        reward_component_stds: Std of weighted reward component values.
        contribution_means: Mean fraction of total signal per component.
        all_returns: Per-episode total returns (for boxplots).
        episode_metrics: Raw EpisodeMetrics per episode.
        checkpoint_path: Path of the checkpoint used (None = untrained agent).
        config_summary: Compact summary of the config used.
    """

    n_episodes: int
    mean_return: float
    std_return: float
    min_return: float
    max_return: float
    mean_soh: float
    mean_soh_loss: float
    mean_ev_satisfaction_rate: float
    mean_pv_utilisation_rate: float
    mean_peak_violations: float
    reward_component_means: dict[str, float]
    reward_component_stds: dict[str, float]
    contribution_means: dict[str, float]
    all_returns: list[float]
    episode_metrics: list[EpisodeMetrics]
    checkpoint_path: str | None
    config_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict.

        Converts numpy scalar types to Python floats so json.dumps() succeeds.

        Returns:
            Nested dict with all fields.  episode_metrics entries use
            EpisodeMetrics.to_dict() which returns plain Python types.
        """
        def _to_python(obj: Any) -> Any:
            """Recursively convert numpy/non-JSON types to Python scalars."""
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: _to_python(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_to_python(v) for v in obj]
            return obj

        d: dict[str, Any] = {
            "n_episodes": self.n_episodes,
            "mean_return": float(self.mean_return),
            "std_return": float(self.std_return),
            "min_return": float(self.min_return),
            "max_return": float(self.max_return),
            "mean_soh": float(self.mean_soh),
            "mean_soh_loss": float(self.mean_soh_loss),
            "mean_ev_satisfaction_rate": float(self.mean_ev_satisfaction_rate),
            "mean_pv_utilisation_rate": float(self.mean_pv_utilisation_rate),
            "mean_peak_violations": float(self.mean_peak_violations),
            "reward_component_means": _to_python(self.reward_component_means),
            "reward_component_stds": _to_python(self.reward_component_stds),
            "contribution_means": _to_python(self.contribution_means),
            "all_returns": [float(r) for r in self.all_returns],
            "episode_metrics": [ep.to_dict() for ep in self.episode_metrics],
            "checkpoint_path": self.checkpoint_path,
            "config_summary": _to_python(self.config_summary),
        }
        return d


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


class Evaluator:
    """Deterministic evaluation of a trained (or untrained) PPO agent.

    Purpose:
        Orchestrate evaluation episodes using a separate environment instance
        with no side effects on the training environment.  Aggregate results
        into an EvaluationResult.

    Inputs:
        config: XMARLConfig — master configuration.
        checkpoint_path: Path to a checkpoint directory produced by Checkpointer.
            If None, the agent uses its initial (random) weights for baseline
            comparison purposes.
        use_synthetic_data: If True, use synthetic profiles (default: True).
        parameter_sharing: If True, one shared PPOAgent for all stations.

    Outputs:
        EvaluationResult via evaluate().

    Design Rationale:
        - A fresh ChargingStationEnvironment is created for evaluation so that
          the RewardManager's normaliser statistics come from the checkpoint,
          not the training run.
        - Agents are set to eval mode (set_training_mode(False)) before each
          evaluation run and restored afterward.
        - The Evaluator never modifies agent weights.
    """

    def __init__(
        self,
        config: XMARLConfig,
        checkpoint_path: str | None = None,
        use_synthetic_data: bool = True,
        parameter_sharing: bool = True,
    ) -> None:
        """Initialise the Evaluator.

        Args:
            config: XMARLConfig with environment, agent, and reward settings.
            checkpoint_path: Optional path to a checkpoint directory.
            use_synthetic_data: Use synthetic data profiles (faster, no disk I/O).
            parameter_sharing: Whether to use a single shared agent for all stations.
        """
        self._config = config
        self._checkpoint_path = checkpoint_path
        self._use_synthetic = use_synthetic_data
        self._parameter_sharing = parameter_sharing

        # Build evaluation environment (fresh instance)
        self._env = ChargingStationEnvironment(
            config=config.env,
            reward_config=config.reward,
            use_synthetic_data=use_synthetic_data,
        )

        # Build agent(s)
        obs_dim = self._env.obs_dim
        action_dim = 1
        n_stations = self._env.n_stations

        device = self._resolve_device(config.training.device)

        if parameter_sharing:
            self._agents: list[PPOAgent] = [
                PPOAgent(obs_dim, action_dim, config.agent, device=device)
            ]
        else:
            self._agents = [
                PPOAgent(obs_dim, action_dim, config.agent, device=device)
                for _ in range(n_stations)
            ]

        # Load checkpoint if provided
        if checkpoint_path is not None:
            self._load_checkpoint(checkpoint_path)
        else:
            logger.info(
                "Evaluator initialised with untrained (random) agent — "
                "this is the random-policy baseline."
            )

        # Metrics accumulator (reset before each evaluate() call)
        self._metrics = MetricsAccumulator(window_size=1000)
        self._last_result: EvaluationResult | None = None

        logger.info(
            "Evaluator ready: checkpoint=%s, stations=%d, obs_dim=%d, "
            "parameter_sharing=%s",
            checkpoint_path,
            n_stations,
            obs_dim,
            parameter_sharing,
        )

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        n_episodes: int = 10,
        seed: int | None = None,
    ) -> EvaluationResult:
        """Run n_episodes deterministic evaluation episodes.

        Args:
            n_episodes: Number of episodes to run.
            seed: Optional base seed for reproducibility.  Each episode
                uses seed + episode_index so episodes differ.

        Returns:
            EvaluationResult with full statistics.
        """
        if n_episodes <= 0:
            raise ValueError(f"n_episodes must be positive, got {n_episodes}")

        # Reset metrics so each evaluate() call is independent
        self._metrics.reset()

        # Set agents to eval mode
        for agent in self._agents:
            agent.set_training_mode(False)

        # Per-episode reward component accumulators (for component stats)
        ep_component_sums: list[dict[str, float]] = []
        ep_contribution_sums: list[dict[str, float]] = []

        try:
            for ep_idx in range(n_episodes):
                ep_seed = None if seed is None else seed + ep_idx
                ep_metrics, comp_totals, contrib_totals = self._run_episode(
                    episode_id=ep_idx, seed=ep_seed
                )
                self._metrics.record_episode(ep_metrics)
                ep_component_sums.append(comp_totals)
                ep_contribution_sums.append(contrib_totals)
        finally:
            # Always restore training mode
            for agent in self._agents:
                agent.set_training_mode(True)

        result = self._build_result(
            n_episodes=n_episodes,
            ep_component_sums=ep_component_sums,
            ep_contribution_sums=ep_contribution_sums,
        )
        self._last_result = result

        logger.info(
            "Evaluation complete: n=%d, mean_return=%.4f (±%.4f), "
            "mean_soh=%.4f, ev_satisfaction=%.3f",
            n_episodes,
            result.mean_return,
            result.std_return,
            result.mean_soh,
            result.mean_ev_satisfaction_rate,
        )
        return result

    def compare(self, other: EvaluationResult) -> dict[str, Any]:
        """Compare the last EvaluationResult to another result.

        Returns percentage improvement of self over other across key metrics.

        Args:
            other: Another EvaluationResult to compare against.

        Returns:
            Dict with improvement percentages for return, SOH, and EV satisfaction.

        Raises:
            RuntimeError: If evaluate() has not been called yet.
        """
        if self._last_result is None:
            raise RuntimeError(
                "compare() called before evaluate(). "
                "Call evaluate() first to produce a result."
            )
        self_result = self._last_result
        return _compute_improvement(self_result, other)

    def to_dataframe(self) -> "pd.DataFrame":  # type: ignore[name-defined]
        """Export episode metrics to a pandas DataFrame.

        Returns:
            DataFrame with one row per episode.

        Raises:
            ImportError: If pandas is not installed.
        """
        return self._metrics.to_dataframe()

    def save_results(self, path: str) -> None:
        """Save the last EvaluationResult to a JSON file.

        Args:
            path: Destination file path (e.g., "results/eval_ppo.json").

        Raises:
            RuntimeError: If evaluate() has not been called yet.
        """
        if self._last_result is None:
            raise RuntimeError(
                "save_results() called before evaluate(). "
                "Call evaluate() first."
            )
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(self._last_result.to_dict(), fh, indent=2)
        logger.info("EvaluationResult saved to %s", path)

    # ------------------------------------------------------------------ #
    # Properties                                                           #
    # ------------------------------------------------------------------ #

    @property
    def agents(self) -> list[PPOAgent]:
        """List of PPOAgent instances used for evaluation."""
        return self._agents

    @property
    def env(self) -> ChargingStationEnvironment:
        """The evaluation environment instance."""
        return self._env

    @property
    def metrics(self) -> MetricsAccumulator:
        """The metrics accumulator (populated after evaluate())."""
        return self._metrics

    # ------------------------------------------------------------------ #
    # Internal episode runner                                              #
    # ------------------------------------------------------------------ #

    def _run_episode(
        self,
        episode_id: int,
        seed: int | None = None,
    ) -> tuple[EpisodeMetrics, dict[str, float], dict[str, float]]:
        """Run one deterministic evaluation episode.

        Args:
            episode_id: Episode index used for EpisodeMetrics.episode_id.
            seed: Optional RNG seed for environment reset.

        Returns:
            Tuple of:
                EpisodeMetrics for the episode.
                Dict of cumulative per-component weighted rewards.
                Dict of mean per-component contribution fractions.
        """
        n_stations = self._env.n_stations
        T = self._env._T

        obs_dict, _ = self._env.reset(seed=seed)

        ep_return = 0.0
        ep_soh_sum = 0.0
        ep_soh_steps = 0
        ep_peak_violations = 0
        ep_pv_util_sum = 0.0
        ep_pv_util_steps = 0

        # Per-component accumulators
        comp_sums: dict[str, float] = {}
        contrib_sums: dict[str, float] = {}
        step_count = 0

        for t in range(T):
            actions_dict: dict[int, float] = {}
            for s_id in range(n_stations):
                agent = self._get_agent(s_id)
                obs = obs_dict[s_id]
                action_np, _lp, _v = agent.select_action(obs, deterministic=True)
                actions_dict[s_id] = float(np.clip(action_np[0], -1.0, 1.0))

            obs_dict, rewards, dones, truncated, infos = self._env.step(actions_dict)
            step_count += 1

            for s_id in range(n_stations):
                r = rewards[s_id]
                ep_return += r

                info = infos[s_id]
                ep_soh_sum += info.get("soh", 1.0)
                ep_soh_steps += 1

                # Peak violation: any charge above threshold
                threshold_per_station = (
                    self._config.env.peak_demand_threshold_kw / n_stations
                )
                if info.get("charge_kw", 0.0) > threshold_per_station:
                    ep_peak_violations += 1

                # PV utilisation (from raw reward components)
                raw = info.get("raw", {})
                if isinstance(raw, dict):
                    pv_util = raw.get("renewable", 0.0)
                    ep_pv_util_sum += pv_util
                    ep_pv_util_steps += 1

                # Accumulate per-component weighted rewards
                weighted = info.get("weighted", {})
                contributions = info.get("contributions", {})
                if isinstance(weighted, dict):
                    for comp_name, val in weighted.items():
                        comp_sums[comp_name] = comp_sums.get(comp_name, 0.0) + val
                if isinstance(contributions, dict):
                    for comp_name, val in contributions.items():
                        contrib_sums[comp_name] = contrib_sums.get(comp_name, 0.0) + float(val)

            if self._env._done:
                break

        # Compute satisfaction: stations where final SOC >= target
        satisfied = 0
        for s_id in range(n_stations):
            final_soc = infos[s_id].get("soc", 0.0)
            if final_soc >= self._config.env.charging_station.min_soc_at_departure:
                satisfied += 1
        satisfaction_rate = satisfied / max(n_stations, 1)

        mean_soh = ep_soh_sum / max(ep_soh_steps, 1)
        # SOH loss = 1.0 (perfect) - current mean_soh
        soh_loss = max(0.0, 1.0 - mean_soh)
        mean_pv_util = ep_pv_util_sum / max(ep_pv_util_steps, 1)

        # Normalise contribution sums to mean per step (per station)
        n_data_points = max(step_count * n_stations, 1)
        contrib_means = {
            k: v / n_data_points for k, v in contrib_sums.items()
        }

        ep_metrics = EpisodeMetrics(
            episode_id=episode_id,
            total_return=ep_return,
            episode_length=step_count,
            reward_components={
                k: v for k, v in comp_sums.items()
            },
            mean_soh=mean_soh,
            soh_loss=soh_loss,
            ev_satisfaction_rate=satisfaction_rate,
            pv_utilisation_rate=mean_pv_util,
            peak_violations=ep_peak_violations,
        )

        logger.debug(
            "Episode %d: return=%.4f, soh=%.4f, satisfaction=%.3f, "
            "peak_violations=%d",
            episode_id,
            ep_return,
            mean_soh,
            satisfaction_rate,
            ep_peak_violations,
        )

        return ep_metrics, comp_sums, contrib_means

    # ------------------------------------------------------------------ #
    # Result aggregation                                                   #
    # ------------------------------------------------------------------ #

    def _build_result(
        self,
        n_episodes: int,
        ep_component_sums: list[dict[str, float]],
        ep_contribution_sums: list[dict[str, float]],
    ) -> EvaluationResult:
        """Build EvaluationResult from accumulated episode data.

        Args:
            n_episodes: Number of episodes run.
            ep_component_sums: Per-episode cumulative weighted component values.
            ep_contribution_sums: Per-episode mean contribution fractions.

        Returns:
            Populated EvaluationResult.
        """
        all_metrics = self._metrics._all_episodes
        all_returns = [ep.total_return for ep in all_metrics]
        summary = self._metrics.get_summary()

        # Per-component means and stds over episodes
        all_comp_names = set()
        for d in ep_component_sums:
            all_comp_names.update(d.keys())

        comp_means: dict[str, float] = {}
        comp_stds: dict[str, float] = {}
        for comp in all_comp_names:
            vals = [d.get(comp, 0.0) for d in ep_component_sums]
            comp_means[comp] = float(np.mean(vals))
            comp_stds[comp] = float(np.std(vals))

        # Contribution means over episodes
        all_contrib_names = set()
        for d in ep_contribution_sums:
            all_contrib_names.update(d.keys())

        contribution_means: dict[str, float] = {}
        for comp in all_contrib_names:
            vals = [d.get(comp, 0.0) for d in ep_contribution_sums]
            contribution_means[comp] = float(np.mean(vals))

        config_summary = {
            "n_stations": self._config.env.charging_station.num_stations,
            "episode_length_hours": self._config.env.charging_station.episode_length_hours,
            "parameter_sharing": self._parameter_sharing,
            "use_synthetic_data": self._use_synthetic,
        }

        return EvaluationResult(
            n_episodes=n_episodes,
            mean_return=float(summary.get("mean_return", float("nan"))),
            std_return=float(summary.get("std_return", 0.0)),
            min_return=float(summary.get("min_return", float("nan"))),
            max_return=float(summary.get("max_return", float("nan"))),
            mean_soh=float(summary.get("mean_soh", float("nan"))),
            mean_soh_loss=float(summary.get("mean_soh_loss", 0.0)),
            mean_ev_satisfaction_rate=float(
                summary.get("mean_ev_satisfaction", 0.0)
            ),
            mean_pv_utilisation_rate=float(
                summary.get("mean_pv_utilisation", 0.0)
            ),
            mean_peak_violations=float(
                summary.get("mean_peak_violations", 0.0)
            ),
            reward_component_means=comp_means,
            reward_component_stds=comp_stds,
            contribution_means=contribution_means,
            all_returns=all_returns,
            episode_metrics=list(all_metrics),
            checkpoint_path=self._checkpoint_path,
            config_summary=config_summary,
        )

    # ------------------------------------------------------------------ #
    # Checkpoint loading                                                   #
    # ------------------------------------------------------------------ #

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """Load agent weights and reward normaliser from a checkpoint directory.

        Args:
            checkpoint_path: Path to the checkpoint directory.
        """
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Checkpoint directory not found: {path}"
            )

        checkpointer = Checkpointer(base_dir=path.parent)
        agent, metadata = checkpointer.load_from_path(
            self._agents[0],
            path=path,
            reward_manager=self._env.reward_manager,
        )
        logger.info(
            "Checkpoint loaded from %s (step=%s)",
            checkpoint_path,
            metadata.get("step", "unknown"),
        )

    # ------------------------------------------------------------------ #
    # Agent selection                                                      #
    # ------------------------------------------------------------------ #

    def _get_agent(self, station_id: int) -> PPOAgent:
        """Return the agent for a given station.

        Args:
            station_id: Station index.

        Returns:
            Shared agent (index 0) if parameter_sharing, else per-station agent.
        """
        if self._parameter_sharing:
            return self._agents[0]
        return self._agents[station_id]

    # ------------------------------------------------------------------ #
    # Utilities                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_device(device_str: str) -> str:
        """Resolve 'auto' device string to 'cuda' or 'cpu'."""
        if device_str == "auto":
            try:
                import torch
                if torch.cuda.is_available():
                    return "cuda"
            except ImportError:
                pass
            return "cpu"
        return device_str

    def __repr__(self) -> str:
        return (
            f"Evaluator("
            f"checkpoint={self._checkpoint_path!r}, "
            f"agents={len(self._agents)}, "
            f"sharing={self._parameter_sharing})"
        )


# ---------------------------------------------------------------------------
# Standalone improvement computation (used by Evaluator and ComparisonRunner)
# ---------------------------------------------------------------------------


def _compute_improvement(
    self_result: EvaluationResult,
    other: EvaluationResult,
) -> dict[str, Any]:
    """Compute percentage improvement of self_result over other.

    Args:
        self_result: The "better" result to compare from.
        other: The baseline result to compare against.

    Returns:
        Dict with improvement percentages for mean_return, mean_soh,
        and ev_satisfaction_rate.
    """
    def _pct(a: float, b: float) -> float:
        """Percentage improvement of a over b."""
        return (a - b) / (abs(b) + 1e-8) * 100.0

    return {
        "return_improvement_pct": _pct(
            self_result.mean_return, other.mean_return
        ),
        "soh_improvement_pct": _pct(
            self_result.mean_soh, other.mean_soh
        ),
        "ev_satisfaction_improvement_pct": _pct(
            self_result.mean_ev_satisfaction_rate,
            other.mean_ev_satisfaction_rate,
        ),
        "self_mean_return": self_result.mean_return,
        "other_mean_return": other.mean_return,
        "self_mean_soh": self_result.mean_soh,
        "other_mean_soh": other.mean_soh,
    }
