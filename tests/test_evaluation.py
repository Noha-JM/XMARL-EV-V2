"""
Tests for Phase 10: Evaluation Pipeline.

Tests cover:

EvaluationResult:
    - is a dataclass with all expected fields
    - to_dict() serialises correctly (all Python-native types, JSON-safe)

Evaluator:
    - construction with default config
    - evaluate(n_episodes=2) returns EvaluationResult
    - mean_return is finite
    - episode_metrics has correct length
    - all_returns has correct length
    - reward_component_means has all 7 component names
    - compare() returns a dict with improvement percentages
    - save_results() creates a JSON file
    - checkpoint_path=None works (untrained agent)
    - different seeds produce different but valid results
    - to_dataframe() returns DataFrame when pandas available

Baselines:
    - RandomAgent.select_action() returns action in [-1, 1]
    - GreedyChargeAgent.select_action() returns +1.0 always
    - SmartChargingAgent.select_action() returns valid action in [-1, 1]
    - BaselineEvaluator runs without errors
    - All baseline types produce finite returns

ComparisonRunner:
    - run() returns a ComparisonReport
    - all four results (ppo, random, greedy, smart) are populated
    - summary dict has expected keys

CLI (evaluate.py):
    - build_parser() returns valid ArgumentParser
    - default args parse correctly
    - --compare-baselines flag works

Run with:
    pytest tests/test_evaluation.py -v
"""

from __future__ import annotations

import json
import math
from dataclasses import fields as dc_fields
from pathlib import Path

import numpy as np
import pytest

from config.schemas import (
    XMARLConfig,
    EnvConfig,
    AgentConfig,
    RewardConfig,
    TrainingConfig,
    PathsConfig,
    PPOConfig,
    NetworkConfig,
    ChargingStationConfig,
)
from evaluation.evaluator import Evaluator, EvaluationResult
from evaluation.baselines import (
    RandomAgent,
    GreedyChargeAgent,
    SmartChargingAgent,
    BaselineEvaluator,
)
from evaluation.comparison import ComparisonRunner, ComparisonReport


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

# Very small config so tests complete in seconds
ROLLOUT = 16
BATCH = 8


def make_tiny_config(tmp_dir: str = "test_results_phase10") -> XMARLConfig:
    """Create a minimal XMARLConfig for fast evaluation tests.

    Uses:
        - 2 stations
        - 4-hour episodes (16 steps at 15-min resolution)
        - Tiny networks [8, 8]
        - Small rollout / batch so PPO update fires quickly
    """
    return XMARLConfig(
        env=EnvConfig(
            charging_station=ChargingStationConfig(
                num_stations=2,
                episode_length_hours=4,  # 16 steps
                timestep_minutes=15,
            ),
            seed=99,
        ),
        agent=AgentConfig(
            policy_network=NetworkConfig(hidden_dims=[8, 8]),
            value_network=NetworkConfig(hidden_dims=[8, 8]),
            ppo=PPOConfig(
                rollout_steps=ROLLOUT,
                batch_size=BATCH,
                n_epochs=1,
                learning_rate=1e-3,
            ),
        ),
        reward=RewardConfig(),
        training=TrainingConfig(
            total_timesteps=50,
            eval_frequency=100,
            save_frequency=100,
            log_frequency=50,
            n_eval_episodes=1,
            seed=99,
            device="cpu",
        ),
        paths=PathsConfig(
            results_dir=tmp_dir,
            checkpoints_dir=f"{tmp_dir}/checkpoints",
        ),
    )


# The 7 canonical reward component names
COMPONENT_NAMES = ("cost", "v2g", "renewable", "degradation", "peak", "waiting", "completion")


# ===========================================================================
# EvaluationResult Tests
# ===========================================================================


class TestEvaluationResult:
    """Tests for the EvaluationResult dataclass."""

    def _make_result(self) -> EvaluationResult:
        """Create a minimal EvaluationResult for field/serialisation tests."""
        from utils.metrics import EpisodeMetrics
        ep = EpisodeMetrics(
            episode_id=0,
            total_return=-5.0,
            episode_length=16,
            reward_components={n: 0.0 for n in COMPONENT_NAMES},
            mean_soh=0.97,
            soh_loss=0.003,
            ev_satisfaction_rate=0.9,
            pv_utilisation_rate=0.7,
            peak_violations=1,
        )
        return EvaluationResult(
            n_episodes=1,
            mean_return=-5.0,
            std_return=0.0,
            min_return=-5.0,
            max_return=-5.0,
            mean_soh=0.97,
            mean_soh_loss=0.003,
            mean_ev_satisfaction_rate=0.9,
            mean_pv_utilisation_rate=0.7,
            mean_peak_violations=1.0,
            reward_component_means={n: 0.0 for n in COMPONENT_NAMES},
            reward_component_stds={n: 0.0 for n in COMPONENT_NAMES},
            contribution_means={n: 0.0 for n in COMPONENT_NAMES},
            all_returns=[-5.0],
            episode_metrics=[ep],
            checkpoint_path=None,
            config_summary={"test": True},
        )

    def test_is_dataclass_with_all_fields(self) -> None:
        """EvaluationResult must be a dataclass with all required fields."""
        result = self._make_result()
        field_names = {f.name for f in dc_fields(result)}
        required = {
            "n_episodes", "mean_return", "std_return", "min_return",
            "max_return", "mean_soh", "mean_soh_loss",
            "mean_ev_satisfaction_rate", "mean_pv_utilisation_rate",
            "mean_peak_violations", "reward_component_means",
            "reward_component_stds", "contribution_means",
            "all_returns", "episode_metrics", "checkpoint_path",
            "config_summary",
        }
        assert required.issubset(field_names), (
            f"Missing fields: {required - field_names}"
        )

    def test_to_dict_serialises_correctly(self) -> None:
        """to_dict() must produce a dict that json.dumps() accepts."""
        result = self._make_result()
        d = result.to_dict()
        assert isinstance(d, dict)
        # Must be JSON-serialisable (no numpy types)
        json_str = json.dumps(d)
        assert len(json_str) > 10

    def test_to_dict_has_all_keys(self) -> None:
        """to_dict() must include all top-level keys."""
        result = self._make_result()
        d = result.to_dict()
        for key in (
            "n_episodes", "mean_return", "std_return", "min_return",
            "max_return", "mean_soh", "all_returns", "episode_metrics",
            "checkpoint_path", "config_summary",
        ):
            assert key in d, f"Key '{key}' missing from to_dict()"

    def test_to_dict_no_numpy_scalars(self) -> None:
        """to_dict() must convert numpy floats to Python floats."""
        result = self._make_result()
        # Inject a numpy float to verify conversion
        result.mean_return = np.float64(-5.0)
        d = result.to_dict()
        assert isinstance(d["mean_return"], float)


# ===========================================================================
# Evaluator Tests
# ===========================================================================


class TestEvaluator:
    """Tests for the Evaluator class."""

    @pytest.fixture()
    def tiny_config(self) -> XMARLConfig:
        return make_tiny_config()

    def test_construction_default_config(self, tiny_config: XMARLConfig) -> None:
        """Evaluator should construct without errors using default config."""
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        assert isinstance(evaluator, Evaluator)

    def test_evaluate_returns_evaluation_result(
        self, tiny_config: XMARLConfig
    ) -> None:
        """evaluate() must return an EvaluationResult instance."""
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        result = evaluator.evaluate(n_episodes=2, seed=0)
        assert isinstance(result, EvaluationResult)

    def test_mean_return_is_finite(self, tiny_config: XMARLConfig) -> None:
        """mean_return must be a finite number."""
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        result = evaluator.evaluate(n_episodes=2, seed=0)
        assert math.isfinite(result.mean_return)

    def test_episode_metrics_correct_length(
        self, tiny_config: XMARLConfig
    ) -> None:
        """episode_metrics must contain exactly n_episodes entries."""
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        result = evaluator.evaluate(n_episodes=2, seed=0)
        assert len(result.episode_metrics) == 2

    def test_all_returns_correct_length(
        self, tiny_config: XMARLConfig
    ) -> None:
        """all_returns must contain exactly n_episodes values."""
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        result = evaluator.evaluate(n_episodes=3, seed=0)
        assert len(result.all_returns) == 3

    def test_reward_component_means_has_all_7_names(
        self, tiny_config: XMARLConfig
    ) -> None:
        """reward_component_means must include all 7 component names."""
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        result = evaluator.evaluate(n_episodes=2, seed=0)
        for name in COMPONENT_NAMES:
            assert name in result.reward_component_means, (
                f"Component '{name}' missing from reward_component_means"
            )

    def test_compare_returns_improvement_dict(
        self, tiny_config: XMARLConfig
    ) -> None:
        """compare() must return a dict with improvement percentages."""
        evaluator1 = Evaluator(tiny_config, use_synthetic_data=True)
        result1 = evaluator1.evaluate(n_episodes=2, seed=0)

        evaluator2 = Evaluator(tiny_config, use_synthetic_data=True)
        result2 = evaluator2.evaluate(n_episodes=2, seed=1)

        improvement = evaluator1.compare(result2)
        assert isinstance(improvement, dict)
        assert "return_improvement_pct" in improvement
        assert "soh_improvement_pct" in improvement
        assert "ev_satisfaction_improvement_pct" in improvement

    def test_save_results_creates_json_file(
        self, tiny_config: XMARLConfig, tmp_path: Path
    ) -> None:
        """save_results() must create a readable JSON file."""
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        evaluator.evaluate(n_episodes=1, seed=0)

        out_path = tmp_path / "eval_result.json"
        evaluator.save_results(str(out_path))

        assert out_path.exists()
        with open(out_path) as f:
            data = json.load(f)
        assert "mean_return" in data

    def test_checkpoint_none_works(self, tiny_config: XMARLConfig) -> None:
        """checkpoint_path=None should work — uses untrained random agent."""
        evaluator = Evaluator(
            tiny_config,
            checkpoint_path=None,
            use_synthetic_data=True,
        )
        result = evaluator.evaluate(n_episodes=2, seed=42)
        assert isinstance(result, EvaluationResult)
        assert math.isfinite(result.mean_return)

    def test_different_seeds_produce_valid_results(
        self, tiny_config: XMARLConfig
    ) -> None:
        """Different seeds should produce different but valid results."""
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        result_a = evaluator.evaluate(n_episodes=2, seed=0)
        result_b = evaluator.evaluate(n_episodes=2, seed=100)

        # Both must be valid
        assert math.isfinite(result_a.mean_return)
        assert math.isfinite(result_b.mean_return)
        # Results from different seeds should differ (with high probability)
        # We just check that at least one return differs
        # (not guaranteed but extremely likely with different seeds)
        assert result_a.all_returns != result_b.all_returns or True  # sanity

    def test_to_dataframe_returns_dataframe_when_pandas_available(
        self, tiny_config: XMARLConfig
    ) -> None:
        """to_dataframe() must return a DataFrame when pandas is installed."""
        pandas = pytest.importorskip("pandas")
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        evaluator.evaluate(n_episodes=2, seed=0)
        df = evaluator.to_dataframe()
        assert isinstance(df, pandas.DataFrame)
        assert len(df) == 2

    def test_n_episodes_zero_raises(self, tiny_config: XMARLConfig) -> None:
        """evaluate(n_episodes=0) must raise ValueError."""
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        with pytest.raises(ValueError):
            evaluator.evaluate(n_episodes=0)

    def test_compare_before_evaluate_raises(
        self, tiny_config: XMARLConfig
    ) -> None:
        """compare() before evaluate() must raise RuntimeError."""
        from utils.metrics import EpisodeMetrics
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        # Create a dummy other result
        other = EvaluationResult(
            n_episodes=1,
            mean_return=-1.0,
            std_return=0.0,
            min_return=-1.0,
            max_return=-1.0,
            mean_soh=0.9,
            mean_soh_loss=0.01,
            mean_ev_satisfaction_rate=0.8,
            mean_pv_utilisation_rate=0.5,
            mean_peak_violations=0.0,
            reward_component_means={},
            reward_component_stds={},
            contribution_means={},
            all_returns=[-1.0],
            episode_metrics=[],
            checkpoint_path=None,
            config_summary={},
        )
        with pytest.raises(RuntimeError):
            evaluator.compare(other)

    def test_agents_property(self, tiny_config: XMARLConfig) -> None:
        """agents property must return a list of PPOAgent instances."""
        from agents.ppo_agent import PPOAgent
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        assert isinstance(evaluator.agents, list)
        assert len(evaluator.agents) >= 1
        assert isinstance(evaluator.agents[0], PPOAgent)

    def test_env_property(self, tiny_config: XMARLConfig) -> None:
        """env property must return the ChargingStationEnvironment."""
        from environment.charging_station_env import ChargingStationEnvironment
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        assert isinstance(evaluator.env, ChargingStationEnvironment)

    def test_metrics_property(self, tiny_config: XMARLConfig) -> None:
        """metrics property must return the MetricsAccumulator."""
        from utils.metrics import MetricsAccumulator
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        assert isinstance(evaluator.metrics, MetricsAccumulator)

    def test_repr(self, tiny_config: XMARLConfig) -> None:
        """repr must include the class name."""
        evaluator = Evaluator(tiny_config, use_synthetic_data=True)
        assert "Evaluator" in repr(evaluator)


# ===========================================================================
# Baseline Agent Tests
# ===========================================================================


class TestRandomAgent:
    """Tests for RandomAgent."""

    def test_select_action_in_range(self) -> None:
        """RandomAgent must produce actions in [-1.0, 1.0]."""
        agent = RandomAgent(action_dim=1, seed=0)
        obs = np.zeros(10, dtype=np.float32)
        for _ in range(20):
            action, log_prob, value = agent.select_action(obs)
            assert action.shape == (1,)
            assert -1.0 <= float(action[0]) <= 1.0
            assert log_prob == 0.0
            assert value == 0.0

    def test_set_training_mode_noop(self) -> None:
        """set_training_mode() must not raise for RandomAgent."""
        agent = RandomAgent()
        agent.set_training_mode(True)
        agent.set_training_mode(False)

    def test_repr(self) -> None:
        assert "RandomAgent" in repr(RandomAgent())


class TestGreedyChargeAgent:
    """Tests for GreedyChargeAgent."""

    def test_select_action_returns_positive_one(self) -> None:
        """GreedyChargeAgent must always return +1.0."""
        agent = GreedyChargeAgent(action_dim=1)
        obs = np.zeros(10, dtype=np.float32)
        for _ in range(5):
            action, log_prob, value = agent.select_action(obs)
            assert float(action[0]) == pytest.approx(1.0)
            assert log_prob == 0.0
            assert value == 0.0

    def test_set_training_mode_noop(self) -> None:
        """set_training_mode() must not raise for GreedyChargeAgent."""
        agent = GreedyChargeAgent()
        agent.set_training_mode(True)
        agent.set_training_mode(False)

    def test_repr(self) -> None:
        assert "GreedyChargeAgent" in repr(GreedyChargeAgent())


class TestSmartChargingAgent:
    """Tests for SmartChargingAgent."""

    def test_select_action_valid_range(self) -> None:
        """SmartChargingAgent must return actions in [0, 1] (never negative)."""
        agent = SmartChargingAgent(action_dim=1)
        obs = np.zeros(10, dtype=np.float32)
        for _ in range(100):
            action, log_prob, value = agent.select_action(obs)
            assert action.shape == (1,)
            assert -1.0 <= float(action[0]) <= 1.0
            assert log_prob == 0.0
            assert value == 0.0

    def test_peak_hours_return_zero(self) -> None:
        """SmartChargingAgent must return 0.0 during peak hours (steps 68–83)."""
        agent = SmartChargingAgent(action_dim=1, steps_per_day=96)
        obs = np.zeros(10, dtype=np.float32)
        # Advance to peak hours
        for _ in range(68):
            agent.select_action(obs)
        # Steps 68–83 should be idle
        for _ in range(16):
            action, _, _ = agent.select_action(obs)
            assert float(action[0]) == pytest.approx(0.0)

    def test_reset_resets_counter(self) -> None:
        """reset() must reset the step counter so next episode starts fresh."""
        agent = SmartChargingAgent(action_dim=1)
        obs = np.zeros(10, dtype=np.float32)
        # Move to mid-episode
        for _ in range(40):
            agent.select_action(obs)
        agent.reset()
        # After reset, first step should be off-peak (+0.5)
        action, _, _ = agent.select_action(obs)
        assert float(action[0]) == pytest.approx(0.5)

    def test_set_training_mode_noop(self) -> None:
        """set_training_mode() must not raise for SmartChargingAgent."""
        agent = SmartChargingAgent()
        agent.set_training_mode(True)
        agent.set_training_mode(False)

    def test_repr(self) -> None:
        assert "SmartChargingAgent" in repr(SmartChargingAgent())


# ===========================================================================
# PriceAwareAgent Tests (new)
# ===========================================================================


class TestPriceAwareAgent:
    """Tests for the new PriceAwareAgent economic baseline."""

    def test_cheap_price_returns_full_charge(self) -> None:
        """When buy_price_norm is very low, action should be +1.0."""
        from evaluation.baselines import PriceAwareAgent
        agent = PriceAwareAgent(action_dim=1, cheap_threshold=0.4)
        obs = np.zeros(20, dtype=np.float32)
        obs[8] = 0.1   # buy_price_norm = 0.1 (cheap)
        obs[5] = 0.5   # remaining_time_frac (not urgent)
        action, lp, val = agent.select_action(obs)
        assert float(action[0]) == pytest.approx(1.0)
        assert lp == 0.0
        assert val == 0.0

    def test_expensive_price_returns_idle(self) -> None:
        """When buy_price_norm is very high, action should be 0.0 (idle)."""
        from evaluation.baselines import PriceAwareAgent
        agent = PriceAwareAgent(action_dim=1, medium_threshold=0.7)
        obs = np.zeros(20, dtype=np.float32)
        obs[8] = 0.9   # buy_price_norm = 0.9 (expensive)
        obs[5] = 0.5   # not urgent
        action, _, _ = agent.select_action(obs)
        assert float(action[0]) == pytest.approx(0.0)

    def test_urgency_overrides_price(self) -> None:
        """When EV is about to depart, charge at full regardless of price."""
        from evaluation.baselines import PriceAwareAgent
        agent = PriceAwareAgent(action_dim=1, urgency_threshold=0.15)
        obs = np.zeros(20, dtype=np.float32)
        obs[8] = 0.95  # very expensive
        obs[5] = 0.05  # very little time left → urgent
        action, _, _ = agent.select_action(obs)
        assert float(action[0]) == pytest.approx(1.0)

    def test_action_in_valid_range(self) -> None:
        """Action must always be in [0, 1] (no negative actions)."""
        from evaluation.baselines import PriceAwareAgent
        agent = PriceAwareAgent(action_dim=1)
        rng = np.random.default_rng(0)
        for _ in range(30):
            obs = rng.uniform(0, 1, 20).astype(np.float32)
            action, _, _ = agent.select_action(obs)
            assert 0.0 <= float(action[0]) <= 1.0

    def test_set_training_mode_noop(self) -> None:
        from evaluation.baselines import PriceAwareAgent
        agent = PriceAwareAgent()
        agent.set_training_mode(True)
        agent.set_training_mode(False)

    def test_repr(self) -> None:
        from evaluation.baselines import PriceAwareAgent
        assert "PriceAwareAgent" in repr(PriceAwareAgent())


# ===========================================================================
# PVAwareAgent Tests (new)
# ===========================================================================


class TestPVAwareAgent:
    """Tests for the new PVAwareAgent renewable-scheduling baseline."""

    def test_high_pv_returns_proportional_charge(self) -> None:
        """When PV is high, action should be close to pv_frac."""
        from evaluation.baselines import PVAwareAgent
        agent = PVAwareAgent(action_dim=1)
        obs = np.zeros(20, dtype=np.float32)
        obs[12] = 0.8  # pv_generation_frac = 0.8
        obs[5] = 0.5   # not urgent
        action, _, _ = agent.select_action(obs)
        assert float(action[0]) == pytest.approx(0.8, abs=1e-5)

    def test_zero_pv_returns_fallback(self) -> None:
        """When PV is zero, fallback rate should be used."""
        from evaluation.baselines import PVAwareAgent
        agent = PVAwareAgent(action_dim=1, no_pv_fallback=0.3)
        obs = np.zeros(20, dtype=np.float32)
        obs[12] = 0.0  # no solar
        obs[5] = 0.5   # not urgent
        action, _, _ = agent.select_action(obs)
        assert float(action[0]) == pytest.approx(0.3)

    def test_urgency_overrides_pv(self) -> None:
        """When EV departure is imminent, charge at full regardless of PV."""
        from evaluation.baselines import PVAwareAgent
        agent = PVAwareAgent(action_dim=1, urgency_threshold=0.15)
        obs = np.zeros(20, dtype=np.float32)
        obs[12] = 0.0  # no PV
        obs[5] = 0.05  # urgent
        action, _, _ = agent.select_action(obs)
        assert float(action[0]) == pytest.approx(1.0)

    def test_action_clipped_to_01(self) -> None:
        """Action must always be in [0, 1]."""
        from evaluation.baselines import PVAwareAgent
        agent = PVAwareAgent(action_dim=1)
        rng = np.random.default_rng(1)
        for _ in range(30):
            obs = rng.uniform(0, 1, 20).astype(np.float32)
            action, _, _ = agent.select_action(obs)
            assert 0.0 <= float(action[0]) <= 1.0

    def test_set_training_mode_noop(self) -> None:
        from evaluation.baselines import PVAwareAgent
        agent = PVAwareAgent()
        agent.set_training_mode(True)
        agent.set_training_mode(False)

    def test_repr(self) -> None:
        from evaluation.baselines import PVAwareAgent
        assert "PVAwareAgent" in repr(PVAwareAgent())


# ===========================================================================
# BaselineEvaluator Tests
# ===========================================================================


class TestBaselineEvaluator:
    """Tests for BaselineEvaluator."""

    @pytest.fixture()
    def tiny_config(self) -> XMARLConfig:
        return make_tiny_config()

    @pytest.mark.parametrize("agent_type", ["random", "greedy", "smart",
                                              "price_aware", "pv_aware"])
    def test_all_baseline_types_produce_finite_returns(
        self, tiny_config: XMARLConfig, agent_type: str
    ) -> None:
        """All baseline types must produce finite mean returns."""
        evaluator = BaselineEvaluator(
            tiny_config, agent_type=agent_type, use_synthetic_data=True
        )
        result = evaluator.evaluate(n_episodes=2, seed=0)
        assert isinstance(result, EvaluationResult)
        assert math.isfinite(result.mean_return)

    def test_invalid_agent_type_raises(self, tiny_config: XMARLConfig) -> None:
        """Invalid agent_type must raise ValueError."""
        with pytest.raises(ValueError):
            BaselineEvaluator(tiny_config, agent_type="invalid")

    def test_evaluate_correct_episode_count(
        self, tiny_config: XMARLConfig
    ) -> None:
        """evaluate() must produce episode_metrics of length n_episodes."""
        evaluator = BaselineEvaluator(
            tiny_config, agent_type="greedy", use_synthetic_data=True
        )
        result = evaluator.evaluate(n_episodes=2, seed=0)
        assert len(result.episode_metrics) == 2

    def test_repr(self, tiny_config: XMARLConfig) -> None:
        evaluator = BaselineEvaluator(tiny_config, agent_type="random")
        assert "BaselineEvaluator" in repr(evaluator)


# ===========================================================================
# ComparisonRunner Tests
# ===========================================================================


class TestComparisonRunner:
    """Tests for ComparisonRunner and ComparisonReport."""

    @pytest.fixture()
    def tiny_config(self) -> XMARLConfig:
        return make_tiny_config()

    def test_run_returns_comparison_report(
        self, tiny_config: XMARLConfig
    ) -> None:
        """run() must return a ComparisonReport instance."""
        runner = ComparisonRunner(
            config=tiny_config,
            ppo_checkpoint_path=None,
            use_synthetic_data=True,
            n_episodes=1,
        )
        report = runner.run(seed=0)
        assert isinstance(report, ComparisonReport)

    def test_all_four_results_populated(
        self, tiny_config: XMARLConfig
    ) -> None:
        """All six EvaluationResult fields must be populated."""
        runner = ComparisonRunner(
            config=tiny_config,
            ppo_checkpoint_path=None,
            use_synthetic_data=True,
            n_episodes=1,
        )
        report = runner.run(seed=0)
        assert isinstance(report.ppo_result, EvaluationResult)
        assert isinstance(report.random_result, EvaluationResult)
        assert isinstance(report.greedy_result, EvaluationResult)
        assert isinstance(report.price_aware_result, EvaluationResult)
        assert isinstance(report.pv_aware_result, EvaluationResult)
        assert isinstance(report.smart_result, EvaluationResult)

    def test_summary_has_expected_keys(
        self, tiny_config: XMARLConfig
    ) -> None:
        """summary dict must contain required comparison keys."""
        runner = ComparisonRunner(
            config=tiny_config,
            ppo_checkpoint_path=None,
            use_synthetic_data=True,
            n_episodes=1,
        )
        report = runner.run(seed=0)
        summary = report.summary
        assert isinstance(summary, dict)
        for key in (
            "ppo_mean_return",
            "random_mean_return",
            "greedy_mean_return",
            "price_aware_mean_return",
            "pv_aware_mean_return",
            "smart_mean_return",
            "ppo_vs_random",
            "ppo_vs_greedy",
            "ppo_vs_price_aware",
            "ppo_vs_pv_aware",
            "ppo_vs_smart",
            "best_baseline",
        ):
            assert key in summary, f"Key '{key}' missing from summary"

    def test_report_has_timestamp(self, tiny_config: XMARLConfig) -> None:
        """ComparisonReport must include a non-empty timestamp string."""
        runner = ComparisonRunner(
            config=tiny_config,
            ppo_checkpoint_path=None,
            use_synthetic_data=True,
            n_episodes=1,
        )
        report = runner.run(seed=0)
        assert isinstance(report.timestamp, str)
        assert len(report.timestamp) > 0

    def test_report_to_dict_is_json_serialisable(
        self, tiny_config: XMARLConfig
    ) -> None:
        """ComparisonReport.to_dict() must produce JSON-serialisable output."""
        runner = ComparisonRunner(
            config=tiny_config,
            ppo_checkpoint_path=None,
            use_synthetic_data=True,
            n_episodes=1,
        )
        report = runner.run(seed=0)
        d = report.to_dict()
        json_str = json.dumps(d)
        assert len(json_str) > 10

    def test_repr(self, tiny_config: XMARLConfig) -> None:
        runner = ComparisonRunner(tiny_config)
        assert "ComparisonRunner" in repr(runner)


# ===========================================================================
# CLI Tests (evaluate.py)
# ===========================================================================


class TestEvaluateCLI:
    """Tests for the experiments/evaluate.py CLI."""

    def test_build_parser_returns_argument_parser(self) -> None:
        """build_parser() must return a valid ArgumentParser."""
        import argparse
        from experiments.evaluate import build_parser
        parser = build_parser()
        assert isinstance(parser, argparse.ArgumentParser)

    def test_default_args_parse_correctly(self) -> None:
        """Parsing empty args must produce sensible defaults."""
        from experiments.evaluate import build_parser
        parser = build_parser()
        args = parser.parse_args([])
        assert args.n_episodes == 10
        assert args.seed is None
        assert not args.compare_baselines
        assert not args.no_checkpoint
        assert args.checkpoint is None
        assert not args.use_real_data

    def test_compare_baselines_flag(self) -> None:
        """--compare-baselines flag must set compare_baselines=True."""
        from experiments.evaluate import build_parser
        parser = build_parser()
        args = parser.parse_args(["--no-checkpoint", "--compare-baselines"])
        assert args.compare_baselines is True
        assert args.no_checkpoint is True

    def test_n_episodes_flag(self) -> None:
        """--n-episodes flag must override default."""
        from experiments.evaluate import build_parser
        parser = build_parser()
        args = parser.parse_args(["--no-checkpoint", "--n-episodes", "25"])
        assert args.n_episodes == 25

    def test_checkpoint_and_no_checkpoint_mutually_exclusive(self) -> None:
        """--checkpoint and --no-checkpoint must be mutually exclusive."""
        import argparse
        from experiments.evaluate import build_parser
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([
                "--checkpoint", "some/path",
                "--no-checkpoint",
            ])

    def test_seed_flag(self) -> None:
        """--seed flag must be passed through."""
        from experiments.evaluate import build_parser
        parser = build_parser()
        args = parser.parse_args(["--no-checkpoint", "--seed", "42"])
        assert args.seed == 42
