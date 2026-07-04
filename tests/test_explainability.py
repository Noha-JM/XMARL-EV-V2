"""
Phase 11 Explainability — Test Suite.

Tests cover:
    GradientAttributor:  saliency, integrated_gradients, batch_saliency,
                         mean_attribution, AttributionResult, top_k
    SHAPExplainer:       construction, shap_available property, explain()
                         raises ImportError when shap not installed,
                         SHAPResult fields and top_k
    CounterfactualExplainer: explain() returns CounterfactualResult,
                         found/not-found paths, changed_features,
                         l2_distance bounded, batch_explain
    FeatureImportanceAggregator: record, finalise, reset, group_importance,
                         degradation_rank, record_from_result, FeatureImportanceResult
    DecisionLogger:      record_step, end_episode, save_json, to_dataframe,
                         n_records, n_episodes, get_episode_records, reset

Run with:
    pytest tests/test_explainability.py -v
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from config.schemas import (
    XMARLConfig, EnvConfig, AgentConfig, RewardConfig, TrainingConfig,
    PathsConfig, PPOConfig, NetworkConfig, ChargingStationConfig,
)
from agents.ppo_agent import PPOAgent
from environment.charging_station_env import ChargingStationEnvironment


from explainability.gradient_attribution import GradientAttributor, AttributionResult
from explainability.shap_explainer import SHAPExplainer, SHAPResult
from explainability.counterfactual import CounterfactualExplainer, CounterfactualResult
from explainability.feature_importance import (
    FeatureImportanceAggregator, FeatureImportanceResult,
)
from explainability.decision_logger import DecisionLogger, StepRecord, EpisodeSummary


# ---------------------------------------------------------------------------
# Fixtures / Helpers
# ---------------------------------------------------------------------------

OBS_DIM = 20  # full feature set


def make_tiny_config() -> XMARLConfig:
    """Minimal XMARLConfig for fast tests."""
    return XMARLConfig(
        env=EnvConfig(
            charging_station=ChargingStationConfig(
                num_stations=1,
                episode_length_hours=4,
                timestep_minutes=15,
            ),
            seed=0,
        ),
        agent=AgentConfig(
            policy_network=NetworkConfig(hidden_dims=[8, 8]),
            value_network=NetworkConfig(hidden_dims=[8, 8]),
            ppo=PPOConfig(rollout_steps=16, batch_size=8, n_epochs=1),
        ),
        reward=RewardConfig(),
        training=TrainingConfig(
            total_timesteps=50, seed=0, device="cpu",
            eval_frequency=100, save_frequency=100, log_frequency=50,
        ),
        paths=PathsConfig(),
    )


@pytest.fixture()
def policy_and_features():
    """Return a small PPOAgent policy and feature names."""
    cfg = make_tiny_config()
    env = ChargingStationEnvironment(
        config=cfg.env, reward_config=cfg.reward, use_synthetic_data=True
    )
    agent = PPOAgent(env.obs_dim, 1, cfg.agent, device="cpu")
    return agent.policy, env.feature_names, env.obs_dim


@pytest.fixture()
def random_obs(policy_and_features):
    _, _, obs_dim = policy_and_features
    return np.random.default_rng(42).uniform(-1, 1, obs_dim).astype(np.float32)


# ---------------------------------------------------------------------------
# AttributionResult Tests
# ---------------------------------------------------------------------------


class TestAttributionResult:
    def _make_result(self, obs_dim=10):
        attr = np.random.default_rng(0).uniform(0, 1, obs_dim).astype(np.float32)
        names = [f"f{i}" for i in range(obs_dim)]
        obs = np.zeros(obs_dim, dtype=np.float32)
        return AttributionResult(
            method="saliency",
            attribution=attr,
            feature_names=names,
            obs=obs,
        )

    def test_ranked_indices_sorted_by_abs_attribution(self):
        result = self._make_result()
        # ranked_indices[0] should have the largest |attribution|
        top_idx = result.ranked_indices[0]
        assert abs(result.attribution[top_idx]) == pytest.approx(
            np.max(np.abs(result.attribution))
        )

    def test_top_k_returns_k_items(self):
        result = self._make_result(obs_dim=10)
        top3 = result.top_k(3)
        assert len(top3) == 3

    def test_top_k_items_are_name_score_tuples(self):
        result = self._make_result()
        for name, score in result.top_k(3):
            assert isinstance(name, str)
            assert isinstance(score, float)

    def test_to_dict_json_serialisable(self):
        result = self._make_result()
        d = result.to_dict()
        json.dumps(d)  # must not raise

    def test_to_dict_has_required_keys(self):
        result = self._make_result()
        d = result.to_dict()
        for key in ("method", "attribution", "feature_names", "ranked_indices", "top5"):
            assert key in d



# ---------------------------------------------------------------------------
# GradientAttributor Tests
# ---------------------------------------------------------------------------


class TestGradientAttributor:
    def test_construction(self, policy_and_features):
        policy, features, _ = policy_and_features
        attr = GradientAttributor(policy, features)
        assert isinstance(attr, GradientAttributor)

    def test_repr_contains_class_name(self, policy_and_features):
        policy, features, _ = policy_and_features
        attr = GradientAttributor(policy, features)
        assert "GradientAttributor" in repr(attr)

    def test_feature_names_property(self, policy_and_features):
        policy, features, _ = policy_and_features
        attr = GradientAttributor(policy, features)
        assert attr.feature_names == features

    def test_saliency_returns_attribution_result(self, policy_and_features, random_obs):
        policy, features, _ = policy_and_features
        attr = GradientAttributor(policy, features)
        result = attr.saliency(random_obs)
        assert isinstance(result, AttributionResult)
        assert result.method == "saliency"

    def test_saliency_attribution_shape(self, policy_and_features, random_obs):
        policy, features, obs_dim = policy_and_features
        attr = GradientAttributor(policy, features)
        result = attr.saliency(random_obs)
        assert result.attribution.shape == (obs_dim,)

    def test_saliency_attribution_is_nonneg(self, policy_and_features, random_obs):
        """Saliency returns |gradient|, so all values should be >= 0."""
        policy, features, _ = policy_and_features
        attr = GradientAttributor(policy, features)
        result = attr.saliency(random_obs)
        assert np.all(result.attribution >= 0.0)

    def test_saliency_attribution_is_finite(self, policy_and_features, random_obs):
        policy, features, _ = policy_and_features
        attr = GradientAttributor(policy, features)
        result = attr.saliency(random_obs)
        assert np.all(np.isfinite(result.attribution))

    def test_saliency_does_not_modify_policy_mode(self, policy_and_features, random_obs):
        """Policy should be in same mode (train/eval) before and after saliency()."""
        policy, features, _ = policy_and_features
        policy.train(True)
        attr = GradientAttributor(policy, features)
        attr.saliency(random_obs)
        assert policy.training  # should still be in train mode

    def test_integrated_gradients_returns_attribution_result(
        self, policy_and_features, random_obs
    ):
        policy, features, _ = policy_and_features
        attr = GradientAttributor(policy, features)
        result = attr.integrated_gradients(random_obs, n_steps=5)
        assert isinstance(result, AttributionResult)
        assert result.method == "integrated_gradients"

    def test_integrated_gradients_shape(self, policy_and_features, random_obs):
        policy, features, obs_dim = policy_and_features
        attr = GradientAttributor(policy, features)
        result = attr.integrated_gradients(random_obs, n_steps=5)
        assert result.attribution.shape == (obs_dim,)

    def test_integrated_gradients_finite(self, policy_and_features, random_obs):
        policy, features, _ = policy_and_features
        attr = GradientAttributor(policy, features)
        result = attr.integrated_gradients(random_obs, n_steps=5)
        assert np.all(np.isfinite(result.attribution))

    def test_integrated_gradients_custom_baseline(
        self, policy_and_features, random_obs
    ):
        policy, features, obs_dim = policy_and_features
        attr = GradientAttributor(policy, features)
        baseline = np.ones(obs_dim, dtype=np.float32) * 0.5
        result = attr.integrated_gradients(random_obs, n_steps=5, baseline=baseline)
        assert result.attribution.shape == (obs_dim,)

    def test_batch_saliency_shape(self, policy_and_features):
        policy, features, obs_dim = policy_and_features
        attr = GradientAttributor(policy, features)
        batch = np.random.default_rng(1).uniform(-1, 1, (4, obs_dim)).astype(np.float32)
        result = attr.batch_saliency(batch)
        assert result.shape == (4, obs_dim)

    def test_mean_attribution_saliency(self, policy_and_features):
        policy, features, obs_dim = policy_and_features
        attr = GradientAttributor(policy, features)
        batch = np.random.default_rng(2).uniform(-1, 1, (3, obs_dim)).astype(np.float32)
        result = attr.mean_attribution(batch, method="saliency")
        assert isinstance(result, AttributionResult)
        assert result.attribution.shape == (obs_dim,)

    def test_mean_attribution_ig(self, policy_and_features):
        policy, features, obs_dim = policy_and_features
        attr = GradientAttributor(policy, features)
        batch = np.random.default_rng(3).uniform(-1, 1, (2, obs_dim)).astype(np.float32)
        result = attr.mean_attribution(batch, method="integrated_gradients", n_steps=3)
        assert isinstance(result, AttributionResult)



# ---------------------------------------------------------------------------
# SHAPExplainer Tests
# ---------------------------------------------------------------------------


class TestSHAPExplainer:
    def test_construction_without_background(self, policy_and_features):
        policy, features, _ = policy_and_features
        explainer = SHAPExplainer(policy, features)
        assert isinstance(explainer, SHAPExplainer)

    def test_construction_with_background(self, policy_and_features):
        policy, features, obs_dim = policy_and_features
        bg = np.zeros((5, obs_dim), dtype=np.float32)
        explainer = SHAPExplainer(policy, features, background_obs=bg)
        assert explainer.background_size == 5

    def test_shap_available_property_is_bool(self, policy_and_features):
        policy, features, _ = policy_and_features
        explainer = SHAPExplainer(policy, features)
        assert isinstance(explainer.shap_available, bool)

    def test_explain_raises_import_error_when_shap_missing(
        self, policy_and_features
    ):
        """When shap is not installed, explain() must raise ImportError."""
        policy, features, obs_dim = policy_and_features
        explainer = SHAPExplainer(policy, features)

        if explainer.shap_available:
            pytest.skip("shap is installed; skipping ImportError test")

        obs_batch = np.zeros((2, obs_dim), dtype=np.float32)
        with pytest.raises(ImportError, match="shap"):
            explainer.explain(obs_batch)

    def test_explain_works_when_shap_available(self, policy_and_features):
        """If shap is installed, explain() must return a SHAPResult."""
        policy, features, obs_dim = policy_and_features
        explainer = SHAPExplainer(policy, features)

        if not explainer.shap_available:
            pytest.skip("shap not installed; skipping SHAPResult test")

        bg = np.zeros((3, obs_dim), dtype=np.float32)
        explainer.update_background(bg)
        obs_batch = np.random.default_rng(0).uniform(-1, 1, (2, obs_dim)).astype(np.float32)
        result = explainer.explain(obs_batch)
        assert isinstance(result, SHAPResult)
        assert result.shap_values.shape == (2, obs_dim)
        assert result.mean_abs_shap.shape == (obs_dim,)

    def test_repr(self, policy_and_features):
        policy, features, _ = policy_and_features
        explainer = SHAPExplainer(policy, features)
        assert "SHAPExplainer" in repr(explainer)

    def test_update_background_resets_explainer(self, policy_and_features):
        policy, features, obs_dim = policy_and_features
        explainer = SHAPExplainer(policy, features)
        explainer._explainer = object()  # fake explainer
        new_bg = np.ones((2, obs_dim), dtype=np.float32)
        explainer.update_background(new_bg)
        assert explainer._explainer is None  # reset on update
        assert explainer.background_size == 2

    def test_feature_names_property(self, policy_and_features):
        policy, features, _ = policy_and_features
        explainer = SHAPExplainer(policy, features)
        assert explainer.feature_names == features


class TestSHAPResult:
    def _make_result(self, n=3, obs_dim=10):
        vals = np.random.default_rng(0).uniform(-1, 1, (n, obs_dim)).astype(np.float32)
        mean_abs = np.mean(np.abs(vals), axis=0).astype(np.float32)
        names = [f"f{i}" for i in range(obs_dim)]
        return SHAPResult(shap_values=vals, feature_names=names, mean_abs_shap=mean_abs)

    def test_top_k_length(self):
        result = self._make_result()
        assert len(result.top_k(3)) == 3

    def test_to_dict_json_serialisable(self):
        result = self._make_result()
        json.dumps(result.to_dict())

    def test_n_samples_set(self):
        result = self._make_result(n=5)
        assert result.n_samples == 5



# ---------------------------------------------------------------------------
# CounterfactualExplainer Tests
# ---------------------------------------------------------------------------


class TestCounterfactualExplainer:
    def test_construction(self, policy_and_features):
        policy, features, _ = policy_and_features
        cf = CounterfactualExplainer(policy, features)
        assert isinstance(cf, CounterfactualExplainer)

    def test_repr(self, policy_and_features):
        policy, features, _ = policy_and_features
        cf = CounterfactualExplainer(policy, features)
        assert "CounterfactualExplainer" in repr(cf)

    def test_explain_returns_counterfactual_result(
        self, policy_and_features, random_obs
    ):
        policy, features, _ = policy_and_features
        cf = CounterfactualExplainer(policy, features, max_iterations=5)
        result = cf.explain(random_obs)
        assert isinstance(result, CounterfactualResult)

    def test_explain_result_has_correct_obs_shape(
        self, policy_and_features, random_obs
    ):
        policy, features, obs_dim = policy_and_features
        cf = CounterfactualExplainer(policy, features, max_iterations=5)
        result = cf.explain(random_obs)
        assert result.original_obs.shape == (obs_dim,)
        assert result.counterfactual_obs.shape == (obs_dim,)

    def test_l2_distance_bounded_by_max_l2_norm(
        self, policy_and_features, random_obs
    ):
        policy, features, _ = policy_and_features
        max_l2 = 1.0
        cf = CounterfactualExplainer(
            policy, features, max_iterations=20, max_l2_norm=max_l2
        )
        result = cf.explain(random_obs)
        # Allow small floating point tolerance
        assert result.l2_distance <= max_l2 + 1e-4

    def test_l2_distance_is_nonneg(self, policy_and_features, random_obs):
        policy, features, _ = policy_and_features
        cf = CounterfactualExplainer(policy, features, max_iterations=5)
        result = cf.explain(random_obs)
        assert result.l2_distance >= 0.0

    def test_n_iterations_bounded_by_max_iterations(
        self, policy_and_features, random_obs
    ):
        policy, features, _ = policy_and_features
        max_iter = 7
        cf = CounterfactualExplainer(policy, features, max_iterations=max_iter)
        result = cf.explain(random_obs)
        assert result.n_iterations <= max_iter

    def test_to_dict_json_serialisable(self, policy_and_features, random_obs):
        policy, features, _ = policy_and_features
        cf = CounterfactualExplainer(policy, features, max_iterations=5)
        result = cf.explain(random_obs)
        json.dumps(result.to_dict())

    def test_found_is_bool(self, policy_and_features, random_obs):
        policy, features, _ = policy_and_features
        cf = CounterfactualExplainer(policy, features, max_iterations=3)
        result = cf.explain(random_obs)
        assert isinstance(result.found, bool)

    def test_changed_features_are_tuples(self, policy_and_features, random_obs):
        policy, features, _ = policy_and_features
        cf = CounterfactualExplainer(policy, features, max_iterations=5)
        result = cf.explain(random_obs)
        for item in result.changed_features:
            assert len(item) == 3  # (name, original, new)

    def test_batch_explain_returns_list(self, policy_and_features):
        policy, features, obs_dim = policy_and_features
        cf = CounterfactualExplainer(policy, features, max_iterations=3)
        batch = np.random.default_rng(5).uniform(-1, 1, (3, obs_dim)).astype(np.float32)
        results = cf.batch_explain(batch)
        assert len(results) == 3
        for r in results:
            assert isinstance(r, CounterfactualResult)

    def test_feature_names_property(self, policy_and_features):
        policy, features, _ = policy_and_features
        cf = CounterfactualExplainer(policy, features)
        assert cf.feature_names == features



# ---------------------------------------------------------------------------
# FeatureImportanceAggregator Tests
# ---------------------------------------------------------------------------


class TestFeatureImportanceAggregator:
    NAMES = [f"f{i}" for i in range(10)]

    def _make_agg(self):
        return FeatureImportanceAggregator(feature_names=self.NAMES)

    def test_construction(self):
        agg = self._make_agg()
        assert isinstance(agg, FeatureImportanceAggregator)
        assert agg.n_steps_recorded == 0

    def test_repr(self):
        agg = self._make_agg()
        assert "FeatureImportanceAggregator" in repr(agg)

    def test_record_increments_count(self):
        agg = self._make_agg()
        for _ in range(5):
            agg.record(np.random.default_rng(0).uniform(0, 1, 10).astype(np.float32))
        assert agg.n_steps_recorded == 5

    def test_record_wrong_shape_raises(self):
        agg = self._make_agg()
        with pytest.raises(ValueError):
            agg.record(np.zeros(5, dtype=np.float32))  # wrong size

    def test_finalise_raises_if_no_records(self):
        agg = self._make_agg()
        with pytest.raises(RuntimeError):
            agg.finalise()

    def test_finalise_returns_importance_result(self):
        agg = self._make_agg()
        rng = np.random.default_rng(0)
        for _ in range(4):
            agg.record(rng.uniform(0, 1, 10).astype(np.float32))
        result = agg.finalise()
        assert isinstance(result, FeatureImportanceResult)

    def test_importance_shape(self):
        agg = self._make_agg()
        for _ in range(3):
            agg.record(np.ones(10, dtype=np.float32))
        result = agg.finalise()
        assert result.importance.shape == (10,)

    def test_importance_is_nonneg(self):
        agg = self._make_agg()
        for _ in range(3):
            agg.record(np.random.default_rng(0).uniform(-1, 1, 10).astype(np.float32))
        result = agg.finalise()
        assert np.all(result.importance >= 0.0)

    def test_ranked_indices_cover_all_features(self):
        agg = self._make_agg()
        agg.record(np.arange(10, dtype=np.float32))
        result = agg.finalise()
        assert sorted(result.ranked_indices) == list(range(10))

    def test_top_k_length(self):
        agg = self._make_agg()
        agg.record(np.arange(10, dtype=np.float32))
        result = agg.finalise()
        assert len(result.top_k(5)) == 5

    def test_reset_clears_records(self):
        agg = self._make_agg()
        agg.record(np.ones(10, dtype=np.float32))
        agg.reset()
        assert agg.n_steps_recorded == 0

    def test_group_importance_keys(self):
        """group_importance must include standard group names."""
        agg = FeatureImportanceAggregator(
            feature_names=[
                "time_sin", "time_cos", "soc", "required_soc", "soc_deficit",
                "remaining_time_frac", "prev_action", "prev_reward",
                "buy_price_norm", "sell_price_norm",
                "charging_power_norm", "discharging_power_norm",
                "pv_generation_frac", "bess_soc",
                "battery_soh", "battery_soh_deficit",
                "battery_soh_loss_episode", "battery_degradation_rate",
                "battery_eol_proximity", "battery_cycle_fraction",
            ]
        )
        attr = np.random.default_rng(0).uniform(0, 1, 20).astype(np.float32)
        agg.record(attr)
        result = agg.finalise()
        for group in ("time", "ev_state", "prices", "power", "pv", "bess", "degradation"):
            assert group in result.group_importance

    def test_record_from_attribution_result(self):
        agg = self._make_agg()
        attr_arr = np.ones(10, dtype=np.float32)
        mock_result = AttributionResult(
            method="saliency",
            attribution=attr_arr,
            feature_names=self.NAMES,
            obs=np.zeros(10, dtype=np.float32),
        )
        agg.record_from_result(mock_result)
        assert agg.n_steps_recorded == 1

    def test_to_dict_json_serialisable(self):
        agg = self._make_agg()
        agg.record(np.ones(10, dtype=np.float32))
        result = agg.finalise()
        json.dumps(result.to_dict())

    def test_n_steps_in_result(self):
        agg = self._make_agg()
        for _ in range(7):
            agg.record(np.ones(10, dtype=np.float32))
        result = agg.finalise()
        assert result.n_steps == 7



# ---------------------------------------------------------------------------
# DecisionLogger Tests
# ---------------------------------------------------------------------------


class TestDecisionLogger:
    NAMES = [f"f{i}" for i in range(10)]

    def _make_logger(self):
        return DecisionLogger(feature_names=self.NAMES)

    def _make_obs(self, obs_dim=10):
        return np.random.default_rng(0).uniform(-1, 1, obs_dim).astype(np.float32)

    def test_construction(self):
        log = self._make_logger()
        assert log.n_records == 0
        assert log.n_episodes == 0

    def test_repr(self):
        log = self._make_logger()
        assert "DecisionLogger" in repr(log)

    def test_record_step_increments_current_records(self):
        log = self._make_logger()
        obs = self._make_obs()
        log.record_step(episode_id=0, timestep=0, station_id=0,
                        obs=obs, action=0.5, reward=-1.0)
        # Not committed until end_episode
        assert log.n_records == 0
        assert len(log._current_episode_records) == 1

    def test_end_episode_commits_records(self):
        log = self._make_logger()
        obs = self._make_obs()
        for t in range(5):
            log.record_step(0, t, 0, obs, 0.0, 0.0)
        summary = log.end_episode(episode_id=0)
        assert log.n_records == 5
        assert log.n_episodes == 1
        assert isinstance(summary, EpisodeSummary)

    def test_end_episode_resets_current_buffer(self):
        log = self._make_logger()
        obs = self._make_obs()
        log.record_step(0, 0, 0, obs, 0.5, 0.0)
        log.end_episode(0)
        assert len(log._current_episode_records) == 0

    def test_end_episode_empty_returns_summary(self):
        log = self._make_logger()
        summary = log.end_episode(episode_id=99)
        assert isinstance(summary, EpisodeSummary)
        assert summary.n_steps == 0

    def test_episode_summaries_accumulate(self):
        log = self._make_logger()
        obs = self._make_obs()
        for ep in range(3):
            log.record_step(ep, 0, 0, obs, 0.0, 0.0)
            log.end_episode(ep)
        assert len(log.episode_summaries) == 3

    def test_get_episode_records(self):
        log = self._make_logger()
        obs = self._make_obs()
        for t in range(4):
            log.record_step(0, t, 0, obs, 0.0, 0.0)
        log.end_episode(0)
        for t in range(2):
            log.record_step(1, t, 0, obs, 0.0, 0.0)
        log.end_episode(1)
        ep0_records = log.get_episode_records(0)
        assert len(ep0_records) == 4
        ep1_records = log.get_episode_records(1)
        assert len(ep1_records) == 2

    def test_save_json_creates_file(self, tmp_path: Path):
        log = self._make_logger()
        obs = self._make_obs()
        log.record_step(0, 0, 0, obs, 0.5, -1.0)
        log.end_episode(0)
        out = tmp_path / "decision_log.json"
        log.save_json(str(out))
        assert out.exists()
        with open(out) as f:
            data = json.load(f)
        assert "episode_summaries" in data
        assert "step_records" in data
        assert data["n_records"] == 1

    def test_save_json_creates_parent_dirs(self, tmp_path: Path):
        log = self._make_logger()
        obs = self._make_obs()
        log.record_step(0, 0, 0, obs, 0.0, 0.0)
        log.end_episode(0)
        deep_path = tmp_path / "a" / "b" / "c" / "log.json"
        log.save_json(str(deep_path))
        assert deep_path.exists()

    def test_to_dataframe_requires_pandas(self):
        pandas = pytest.importorskip("pandas")
        log = self._make_logger()
        obs = self._make_obs()
        for t in range(3):
            log.record_step(0, t, 0, obs, float(t), 0.0)
        log.end_episode(0)
        df = log.to_dataframe()
        assert isinstance(df, pandas.DataFrame)
        assert len(df) == 3

    def test_to_episode_dataframe(self):
        pandas = pytest.importorskip("pandas")
        log = self._make_logger()
        obs = self._make_obs()
        for ep in range(2):
            log.record_step(ep, 0, 0, obs, 0.0, 0.0)
            log.end_episode(ep)
        df = log.to_episode_dataframe()
        assert isinstance(df, pandas.DataFrame)
        assert len(df) == 2

    def test_record_with_attribution(self):
        """record_step with an AttributionResult should populate top_features."""
        log = self._make_logger()
        obs = self._make_obs()
        attr_arr = np.arange(10, dtype=np.float32)
        mock_attr = AttributionResult(
            method="saliency",
            attribution=attr_arr,
            feature_names=self.NAMES,
            obs=obs,
        )
        log.record_step(0, 0, 0, obs, 0.5, -1.0, attribution=mock_attr)
        log.end_episode(0)
        record = log.get_episode_records(0)[0]
        assert len(record.top_features) > 0

    def test_reset_clears_all_state(self):
        log = self._make_logger()
        obs = self._make_obs()
        for t in range(3):
            log.record_step(0, t, 0, obs, 0.0, 0.0)
        log.end_episode(0)
        log.reset()
        assert log.n_records == 0
        assert log.n_episodes == 0

    def test_summary_total_reward(self):
        log = self._make_logger()
        obs = self._make_obs()
        for t in range(3):
            log.record_step(0, t, 0, obs, 0.0, reward=float(t))
        summary = log.end_episode(0)
        # total_reward = 0 + 1 + 2 = 3
        assert summary.total_reward == pytest.approx(3.0)

    def test_max_steps_cap(self):
        """Records beyond max_steps_per_episode should be silently dropped."""
        log = DecisionLogger(feature_names=self.NAMES, max_steps_per_episode=3)
        obs = self._make_obs()
        for t in range(10):  # try to record 10 steps
            log.record_step(0, t, 0, obs, 0.0, 0.0)
        assert len(log._current_episode_records) == 3  # capped at 3



# ---------------------------------------------------------------------------
# Integration: Evaluator + GradientAttributor together
# ---------------------------------------------------------------------------


class TestExplainabilityIntegration:
    """End-to-end: run one eval episode and compute attributions."""

    def test_saliency_over_eval_episode(self):
        """GradientAttributor should produce valid attributions over a full episode."""
        cfg = make_tiny_config()
        env = ChargingStationEnvironment(
            config=cfg.env, reward_config=cfg.reward, use_synthetic_data=True
        )
        agent = PPOAgent(env.obs_dim, 1, cfg.agent, device="cpu")
        attributor = GradientAttributor(agent.policy, env.feature_names)
        agg = FeatureImportanceAggregator(
            feature_names=env.feature_names, attribution_source="saliency"
        )
        log = DecisionLogger(feature_names=env.feature_names)

        agent.set_training_mode(False)
        obs_dict, _ = env.reset(seed=0)

        for t in range(env._T):
            obs = obs_dict[0]
            action_np, _, _ = agent.select_action(obs, deterministic=True)
            action_f = float(np.clip(action_np[0], -1.0, 1.0))

            # Compute attribution for station 0
            attr_result = attributor.saliency(obs)
            agg.record(attr_result.attribution)
            log.record_step(
                episode_id=0, timestep=t, station_id=0,
                obs=obs, action=action_f, reward=0.0,
                attribution=attr_result,
            )

            obs_dict, _, _, _, _ = env.step({0: action_f})
            if env._done:
                break

        importance = agg.finalise()
        summary = log.end_episode(0)

        assert importance.importance.shape == (env.obs_dim,)
        assert np.all(importance.importance >= 0.0)
        assert np.all(np.isfinite(importance.importance))
        assert importance.n_steps > 0
        assert summary.n_steps > 0
        assert "degradation" in importance.group_importance

    def test_counterfactual_integration(self):
        """CounterfactualExplainer should work on a real observation."""
        cfg = make_tiny_config()
        env = ChargingStationEnvironment(
            config=cfg.env, reward_config=cfg.reward, use_synthetic_data=True
        )
        agent = PPOAgent(env.obs_dim, 1, cfg.agent, device="cpu")
        cf = CounterfactualExplainer(
            agent.policy, env.feature_names,
            step_size=0.1, max_iterations=10, max_l2_norm=3.0,
        )

        obs_dict, _ = env.reset(seed=0)
        obs = obs_dict[0]
        result = cf.explain(obs)

        assert isinstance(result, CounterfactualResult)
        assert result.original_obs.shape == (env.obs_dim,)
        assert result.l2_distance <= 3.0 + 1e-4
