"""
Baseline agents for XMARL-EV V2 — updated with paper-quality baselines.

Purpose:
    Provide deterministic baseline policies covering the spectrum from naive
    to domain-informed.  The five baselines chosen match best-practice
    recommendations for smart EV charging papers:

        RandomAgent          — lower bound (uniform random)
        GreedyChargeAgent    — naive upper-energy bound (always max charge)
        PriceAwareAgent      — strong economic baseline (charges when cheap)
        PVAwareAgent         — renewable scheduling baseline (charges on solar)
        SmartChargingAgent   — retained for backwards compatibility

    All baselines implement the same interface as PPOAgent.select_action()
    so they are interchangeable in the evaluation loop.

Observation index constants (from ObservationBuilder with all features on):
    IDX_BUY_PRICE_NORM  = 8   (buy_price_norm ∈ [0, 1])
    IDX_PV_FRAC         = 12  (pv_generation_frac ∈ [0, 1])
    IDX_SOC             = 2   (soc ∈ [0, 1])
    IDX_REMAINING_TIME  = 5   (remaining_time_frac ∈ [0, 1])
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

import numpy as np

from config.schemas import XMARLConfig
from environment.charging_station_env import ChargingStationEnvironment
from utils.metrics import MetricsAccumulator, EpisodeMetrics
from evaluation.evaluator import EvaluationResult, _compute_improvement

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Observation feature indices (must match ObservationBuilder layout)
# ---------------------------------------------------------------------------
_IDX_SOC = 2
_IDX_REMAINING_TIME = 5
_IDX_BUY_PRICE_NORM = 8
_IDX_PV_FRAC = 12   # only present when include_pv_features=True


# ---------------------------------------------------------------------------
# Baseline Protocol (interface)
# ---------------------------------------------------------------------------


@runtime_checkable
class BaselineAgent(Protocol):
    """Protocol defining the interface for all baseline agents.

    Purpose:
        Ensures all baselines expose the same select_action() and
        set_training_mode() interface as PPOAgent so they are interchangeable
        in the evaluation loop.
    """

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """Select an action given an observation.

        Args:
            obs: Observation vector of shape (obs_dim,).
            deterministic: If True, use the policy's deterministic mode.
                           Baselines always behave deterministically.

        Returns:
            Tuple of (action, log_prob, value) where log_prob=0.0 and value=0.0
            for all baselines (they have no learned value function).
        """
        ...

    def set_training_mode(self, training: bool) -> None:
        """No-op for baselines — they have no training/eval mode distinction."""
        ...


# ---------------------------------------------------------------------------
# RandomAgent
# ---------------------------------------------------------------------------


class RandomAgent:
    """Uniformly random action baseline.

    Purpose:
        Selects actions uniformly at random in [-1, 1] per station.
        Useful as the lower bound for comparison.

    Design Rationale:
        The random policy provides the "floor" performance.  Any trained
        agent should significantly outperform random.  If it doesn't, the
        reward signal likely has issues.
    """

    def __init__(self, action_dim: int = 1, seed: int | None = None) -> None:
        """Initialise random agent.

        Args:
            action_dim: Dimension of the action vector (default 1).
            seed: Optional seed for reproducibility.
        """
        self._action_dim = action_dim
        self._rng = np.random.default_rng(seed)

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """Select a uniformly random action in [-1, 1].

        Args:
            obs: Observation vector (not used).
            deterministic: Ignored — random policy has no deterministic mode.

        Returns:
            Tuple of (action, log_prob=0.0, value=0.0).
        """
        action = self._rng.uniform(-1.0, 1.0, size=(self._action_dim,)).astype(
            np.float32
        )
        return action, 0.0, 0.0

    def set_training_mode(self, training: bool) -> None:
        """No-op — random policy has no training/eval distinction."""

    def __repr__(self) -> str:
        return f"RandomAgent(action_dim={self._action_dim})"


# ---------------------------------------------------------------------------
# GreedyChargeAgent
# ---------------------------------------------------------------------------


class GreedyChargeAgent:
    """Always-charge-at-maximum-rate baseline.

    Purpose:
        Charges every EV at full power (+1.0) at every timestep.
        Maximises energy delivery but ignores costs, degradation, and grid impact.

    Design Rationale:
        This baseline answers the question: "What happens if we just charge
        everything as fast as possible?"  It typically performs poorly due to
        high peak demand penalties and battery degradation.
    """

    def __init__(self, action_dim: int = 1) -> None:
        """Initialise greedy charge agent.

        Args:
            action_dim: Dimension of the action vector (default 1).
        """
        self._action_dim = action_dim

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """Always return maximum charge action (+1.0).

        Args:
            obs: Observation vector (not used).
            deterministic: Ignored.

        Returns:
            Tuple of (action=[+1.0, ...], log_prob=0.0, value=0.0).
        """
        action = np.ones(self._action_dim, dtype=np.float32)
        return action, 0.0, 0.0

    def set_training_mode(self, training: bool) -> None:
        """No-op — greedy policy has no training/eval distinction."""

    def __repr__(self) -> str:
        return f"GreedyChargeAgent(action_dim={self._action_dim})"


# ---------------------------------------------------------------------------
# PriceAwareAgent  (NEW — replaces SmartChargingAgent as the economic baseline)
# ---------------------------------------------------------------------------


class PriceAwareAgent:
    """Price-aware heuristic charging baseline.

    Purpose:
        A strong economic baseline that reads the actual normalised buy price
        directly from the observation vector and makes proportional charging
        decisions.  This is more realistic than the time-of-use heuristic
        because it responds to the actual price signal the agent observes.

    Policy:
        cheap_threshold  = 0.40  (buy_price_norm ≤ 0.40 → full charge)
        medium_threshold = 0.70  (0.40 < price ≤ 0.70 → half charge)
        expensive        = price > 0.70 → idle (no charging)

        Additionally, if remaining_time_frac < urgency_threshold (EV about
        to depart with low SOC), charge at full rate regardless of price.

    Design Rationale:
        This directly uses the price feature the PPO agent can also observe.
        It represents a rational, non-learning economic strategy and is a
        much stronger baseline than the pure time-of-use SmartChargingAgent.

    Args:
        action_dim: Action dimension (default 1).
        cheap_threshold: Price normalised below this → full charge (default 0.4).
        medium_threshold: Price below this → half charge (default 0.7).
        urgency_threshold: remaining_time_frac below this → always charge (default 0.15).
        obs_buy_price_idx: Index of buy_price_norm in the observation vector.
        obs_remaining_idx: Index of remaining_time_frac in the observation vector.
    """

    def __init__(
        self,
        action_dim: int = 1,
        cheap_threshold: float = 0.40,
        medium_threshold: float = 0.70,
        urgency_threshold: float = 0.15,
        obs_buy_price_idx: int = _IDX_BUY_PRICE_NORM,
        obs_remaining_idx: int = _IDX_REMAINING_TIME,
    ) -> None:
        self._action_dim = action_dim
        self._cheap = cheap_threshold
        self._medium = medium_threshold
        self._urgency = urgency_threshold
        self._price_idx = obs_buy_price_idx
        self._remaining_idx = obs_remaining_idx

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """Select charging action based on observed buy price.

        Args:
            obs: Observation vector — reads buy_price_norm and remaining_time_frac.
            deterministic: Ignored — policy is always deterministic.

        Returns:
            Tuple of (action, log_prob=0.0, value=0.0).
        """
        # Safely extract features (fall back to 0 if obs is shorter)
        price = float(obs[self._price_idx]) if len(obs) > self._price_idx else 0.5
        remaining = float(obs[self._remaining_idx]) if len(obs) > self._remaining_idx else 1.0

        # Urgency override: EV about to depart — charge regardless of price
        if remaining < self._urgency:
            action_val = 1.0
        elif price <= self._cheap:
            action_val = 1.0    # cheap electricity → full charge
        elif price <= self._medium:
            action_val = 0.5    # moderate price → half charge
        else:
            action_val = 0.0    # expensive → idle

        action = np.full(self._action_dim, action_val, dtype=np.float32)
        return action, 0.0, 0.0

    def set_training_mode(self, training: bool) -> None:
        """No-op."""

    def __repr__(self) -> str:
        return (
            f"PriceAwareAgent(cheap≤{self._cheap}, medium≤{self._medium}, "
            f"urgency<{self._urgency})"
        )


# ---------------------------------------------------------------------------
# PVAwareAgent  (NEW — renewable scheduling baseline)
# ---------------------------------------------------------------------------


class PVAwareAgent:
    """PV-aware heuristic charging baseline.

    Purpose:
        A renewable-scheduling baseline that maximises solar utilisation by
        charging proportionally to the current PV generation fraction.
        This directly tests the hypothesis that PPO learns to exploit
        renewable energy beyond what a simple heuristic can achieve.

    Policy:
        action = pv_generation_frac (proportional charging on solar)
        If PV is zero, use price-aware fallback (charge at 0.3 — slow off-peak).
        If remaining_time_frac < urgency_threshold, charge at full rate.

    Design Rationale:
        This represents a solar-following strategy: charge hard when sun is
        available, slow-charge otherwise.  It is a strong renewable baseline
        and directly competes with the ``renewable`` reward component.

    Args:
        action_dim: Action dimension (default 1).
        pv_obs_idx: Index of pv_generation_frac in the observation vector.
        remaining_idx: Index of remaining_time_frac.
        no_pv_fallback: Action to use when PV = 0 (default 0.3).
        urgency_threshold: remaining_time_frac below this → full charge.
    """

    def __init__(
        self,
        action_dim: int = 1,
        pv_obs_idx: int = _IDX_PV_FRAC,
        remaining_idx: int = _IDX_REMAINING_TIME,
        no_pv_fallback: float = 0.3,
        urgency_threshold: float = 0.15,
    ) -> None:
        self._action_dim = action_dim
        self._pv_idx = pv_obs_idx
        self._remaining_idx = remaining_idx
        self._fallback = no_pv_fallback
        self._urgency = urgency_threshold

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """Select charging action proportional to PV generation.

        Args:
            obs: Observation vector.
            deterministic: Ignored.

        Returns:
            Tuple of (action, log_prob=0.0, value=0.0).
        """
        pv = float(obs[self._pv_idx]) if len(obs) > self._pv_idx else 0.0
        remaining = float(obs[self._remaining_idx]) if len(obs) > self._remaining_idx else 1.0

        if remaining < self._urgency:
            action_val = 1.0
        elif pv > 1e-3:
            action_val = float(np.clip(pv, 0.0, 1.0))
        else:
            action_val = self._fallback

        action = np.full(self._action_dim, action_val, dtype=np.float32)
        return action, 0.0, 0.0

    def set_training_mode(self, training: bool) -> None:
        """No-op."""

    def __repr__(self) -> str:
        return (
            f"PVAwareAgent(pv_idx={self._pv_idx}, fallback={self._fallback}, "
            f"urgency<{self._urgency})"
        )


# ---------------------------------------------------------------------------
# SmartChargingAgent
# ---------------------------------------------------------------------------


class SmartChargingAgent:
    """Rule-based smart charging baseline.

    Purpose:
        A simple heuristic that exploits time-of-use tariff structure:
        - Off-peak hours (steps 0–27 and 84–95, i.e., 00:00–07:00 and 21:00–24:00):
          charge at half rate (+0.5).
        - Mid-peak hours (steps 28–67, i.e., 07:00–17:00): charge at full rate (+1.0).
        - Peak hours (steps 68–83, i.e., 17:00–21:00): idle (0.0) to avoid peak tariff.

    Design Rationale:
        This approximates a typical time-of-use (ToU) smart charging strategy
        used in industry.  It does NOT require observing the actual price —
        it uses the timestep modulo to infer the approximate tariff period.

        The step thresholds are derived from the synthetic tariff profile in
        ChargingStationEnvironment._load_synthetic_data():
            peak_steps = range(68, 84)    # 17:00–21:00  (buy = 0.28 $/kWh)
            mid_steps  = range(28, 68)    # 07:00–17:00  (buy = 0.14 $/kWh)
            off_peak   = otherwise        # 00:00–07:00  (buy = 0.10 $/kWh)
    """

    # Timestep thresholds (based on 96-step 24-hour day at 15-min resolution)
    _PEAK_START: int = 68    # 17:00
    _PEAK_END: int = 84      # 21:00
    _MID_START: int = 28     # 07:00
    _MID_END: int = 68       # 17:00

    def __init__(
        self,
        action_dim: int = 1,
        steps_per_day: int = 96,
    ) -> None:
        """Initialise smart charging agent.

        Args:
            action_dim: Dimension of the action vector (default 1).
            steps_per_day: Number of timesteps per full day (default 96 for
                15-minute resolution).
        """
        self._action_dim = action_dim
        self._steps_per_day = steps_per_day
        self._step_counter: int = 0

    def select_action(
        self,
        obs: np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """Select action based on time-of-use heuristic.

        Uses the internal step counter (modulo steps_per_day) to determine
        the current tariff period.

        Args:
            obs: Observation vector (not used — pure time-of-use rule).
            deterministic: Ignored — rule-based policy is always deterministic.

        Returns:
            Tuple of (action, log_prob=0.0, value=0.0).
            action values:
              +1.0 during mid-peak (07:00–17:00)
              +0.5 during off-peak (00:00–07:00 and 21:00–24:00)
               0.0 during peak     (17:00–21:00)
        """
        step_in_day = self._step_counter % self._steps_per_day
        self._step_counter += 1

        if self._PEAK_START <= step_in_day < self._PEAK_END:
            # Peak hours: idle to avoid peak tariff
            action_val = 0.0
        elif self._MID_START <= step_in_day < self._MID_END:
            # Mid-peak hours: charge at full rate (price is moderate)
            action_val = 1.0
        else:
            # Off-peak hours: charge at half rate (cheap tariff)
            action_val = 0.5

        action = np.full(self._action_dim, action_val, dtype=np.float32)
        return action, 0.0, 0.0

    def reset(self) -> None:
        """Reset the step counter (call before each episode)."""
        self._step_counter = 0

    def set_training_mode(self, training: bool) -> None:
        """No-op — rule-based policy has no training/eval distinction."""

    def __repr__(self) -> str:
        return f"SmartChargingAgent(action_dim={self._action_dim})"


# ---------------------------------------------------------------------------
# BaselineEvaluator
# ---------------------------------------------------------------------------


class BaselineEvaluator:
    """Evaluator for rule-based and random baseline agents.

    Purpose:
        Runs evaluation episodes using a baseline agent (not PPOAgent) and
        produces an EvaluationResult for comparison with the trained PPO agent.

    Inputs:
        config: XMARLConfig.
        agent_type: One of 'random', 'greedy', 'smart'.
        use_synthetic_data: Use synthetic environment data (default True).

    Outputs:
        EvaluationResult via evaluate().
    """

    _VALID_TYPES: frozenset[str] = frozenset(
        {"random", "greedy", "smart", "price_aware", "pv_aware"}
    )

    def __init__(
        self,
        config: XMARLConfig,
        agent_type: str = "greedy",
        use_synthetic_data: bool = True,
    ) -> None:
        """Initialise the baseline evaluator.

        Args:
            config: XMARLConfig.
            agent_type: Which baseline to use:
                'random'      — uniform random actions
                'greedy'      — always max charge
                'price_aware' — charge when electricity is cheap (strong economic baseline)
                'pv_aware'    — charge proportional to solar generation
                'smart'       — original time-of-use heuristic (kept for backwards compat)
            use_synthetic_data: If True, use synthetic environment data.

        Raises:
            ValueError: If agent_type is not recognised.
        """
        if agent_type not in self._VALID_TYPES:
            raise ValueError(
                f"agent_type must be one of {self._VALID_TYPES}, "
                f"got '{agent_type}'"
            )
        self._config = config
        self._agent_type = agent_type
        self._use_synthetic = use_synthetic_data

        # Build evaluation environment
        self._env = ChargingStationEnvironment(
            config=config.env,
            reward_config=config.reward,
            use_synthetic_data=use_synthetic_data,
        )

        n_stations = self._env.n_stations
        action_dim = 1

        # Build baseline agent
        self._agent: (
            RandomAgent | GreedyChargeAgent | PriceAwareAgent
            | PVAwareAgent | SmartChargingAgent
        )
        if agent_type == "random":
            self._agent = RandomAgent(action_dim=action_dim)
        elif agent_type == "greedy":
            self._agent = GreedyChargeAgent(action_dim=action_dim)
        elif agent_type == "price_aware":
            self._agent = PriceAwareAgent(action_dim=action_dim)
        elif agent_type == "pv_aware":
            self._agent = PVAwareAgent(action_dim=action_dim)
        else:  # 'smart' — backwards compat
            self._agent = SmartChargingAgent(action_dim=action_dim)

        self._metrics = MetricsAccumulator(window_size=1000)
        self._last_result: EvaluationResult | None = None

        logger.info(
            "BaselineEvaluator ready: agent_type=%s, stations=%d",
            agent_type,
            n_stations,
        )

    def evaluate(
        self,
        n_episodes: int = 10,
        seed: int | None = None,
    ) -> EvaluationResult:
        """Run n_episodes of the baseline agent.

        Args:
            n_episodes: Number of evaluation episodes.
            seed: Optional base seed.

        Returns:
            EvaluationResult with full statistics.
        """
        if n_episodes <= 0:
            raise ValueError(f"n_episodes must be positive, got {n_episodes}")

        self._metrics.reset()

        ep_component_sums: list[dict[str, float]] = []
        ep_contribution_sums: list[dict[str, float]] = []

        for ep_idx in range(n_episodes):
            ep_seed = None if seed is None else seed + ep_idx

            # Reset step counter for SmartChargingAgent at each episode
            if isinstance(self._agent, SmartChargingAgent):
                self._agent.reset()
            ep_metrics, comp_sums, contrib_means = self._run_episode(
                episode_id=ep_idx, seed=ep_seed
            )
            self._metrics.record_episode(ep_metrics)
            ep_component_sums.append(comp_sums)
            ep_contribution_sums.append(contrib_means)

        result = self._build_result(
            n_episodes=n_episodes,
            ep_component_sums=ep_component_sums,
            ep_contribution_sums=ep_contribution_sums,
        )
        self._last_result = result

        logger.info(
            "Baseline '%s' evaluation: n=%d, mean_return=%.4f (±%.4f)",
            self._agent_type,
            n_episodes,
            result.mean_return,
            result.std_return,
        )
        return result

    def _run_episode(
        self,
        episode_id: int,
        seed: int | None = None,
    ) -> tuple[EpisodeMetrics, dict[str, float], dict[str, float]]:
        """Run one evaluation episode with the baseline agent.

        Args:
            episode_id: Episode index.
            seed: Optional RNG seed for environment reset.

        Returns:
            Tuple of (EpisodeMetrics, component_sums, contribution_means).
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

        comp_sums: dict[str, float] = {}
        contrib_sums: dict[str, float] = {}
        step_count = 0

        for t in range(T):
            actions_dict: dict[int, float] = {}
            for s_id in range(n_stations):
                obs = obs_dict[s_id]
                action_np, _lp, _v = self._agent.select_action(
                    obs, deterministic=True
                )
                actions_dict[s_id] = float(np.clip(action_np[0], -1.0, 1.0))

            obs_dict, rewards, dones, truncated, infos = self._env.step(
                actions_dict
            )
            step_count += 1

            for s_id in range(n_stations):
                r = rewards[s_id]
                ep_return += r

                info = infos[s_id]
                ep_soh_sum += info.get("soh", 1.0)
                ep_soh_steps += 1

                threshold_per_station = (
                    self._config.env.peak_demand_threshold_kw / n_stations
                )
                if info.get("charge_kw", 0.0) > threshold_per_station:
                    ep_peak_violations += 1

                raw = info.get("raw", {})
                if isinstance(raw, dict):
                    pv_util = raw.get("renewable", 0.0)
                    ep_pv_util_sum += pv_util
                    ep_pv_util_steps += 1

                weighted = info.get("weighted", {})
                contributions = info.get("contributions", {})
                if isinstance(weighted, dict):
                    for comp_name, val in weighted.items():
                        comp_sums[comp_name] = comp_sums.get(comp_name, 0.0) + val
                if isinstance(contributions, dict):
                    for comp_name, val in contributions.items():
                        contrib_sums[comp_name] = (
                            contrib_sums.get(comp_name, 0.0) + float(val)
                        )

            if self._env._done:
                break

        # Satisfaction rate
        satisfied = 0
        for s_id in range(n_stations):
            final_soc = infos[s_id].get("soc", 0.0)
            if final_soc >= self._config.env.charging_station.min_soc_at_departure:
                satisfied += 1
        satisfaction_rate = satisfied / max(n_stations, 1)

        mean_soh = ep_soh_sum / max(ep_soh_steps, 1)
        soh_loss = max(0.0, 1.0 - mean_soh)
        mean_pv_util = ep_pv_util_sum / max(ep_pv_util_steps, 1)

        n_data_points = max(step_count * n_stations, 1)
        contrib_means = {k: v / n_data_points for k, v in contrib_sums.items()}

        ep_metrics = EpisodeMetrics(
            episode_id=episode_id,
            total_return=ep_return,
            episode_length=step_count,
            reward_components=dict(comp_sums),
            mean_soh=mean_soh,
            soh_loss=soh_loss,
            ev_satisfaction_rate=satisfaction_rate,
            pv_utilisation_rate=mean_pv_util,
            peak_violations=ep_peak_violations,
        )
        return ep_metrics, comp_sums, contrib_means

    def _build_result(
        self,
        n_episodes: int,
        ep_component_sums: list[dict[str, float]],
        ep_contribution_sums: list[dict[str, float]],
    ) -> EvaluationResult:
        """Build EvaluationResult from accumulated data.

        Args:
            n_episodes: Number of episodes run.
            ep_component_sums: Per-episode component reward totals.
            ep_contribution_sums: Per-episode mean contribution fractions.

        Returns:
            EvaluationResult.
        """
        import numpy as np

        all_metrics = self._metrics._all_episodes
        summary = self._metrics.get_summary()

        all_comp_names: set[str] = set()
        for d in ep_component_sums:
            all_comp_names.update(d.keys())

        comp_means: dict[str, float] = {}
        comp_stds: dict[str, float] = {}
        for comp in all_comp_names:
            vals = [d.get(comp, 0.0) for d in ep_component_sums]
            comp_means[comp] = float(np.mean(vals))
            comp_stds[comp] = float(np.std(vals))

        all_contrib_names: set[str] = set()
        for d in ep_contribution_sums:
            all_contrib_names.update(d.keys())

        contribution_means: dict[str, float] = {}
        for comp in all_contrib_names:
            vals = [d.get(comp, 0.0) for d in ep_contribution_sums]
            contribution_means[comp] = float(np.mean(vals))

        config_summary = {
            "agent_type": self._agent_type,
            "n_stations": self._config.env.charging_station.num_stations,
            "episode_length_hours": self._config.env.charging_station.episode_length_hours,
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
            all_returns=[ep.total_return for ep in all_metrics],
            episode_metrics=list(all_metrics),
            checkpoint_path=None,
            config_summary=config_summary,
        )

    def __repr__(self) -> str:
        return (
            f"BaselineEvaluator("
            f"agent_type={self._agent_type!r}, "
            f"stations={self._env.n_stations})"
        )
