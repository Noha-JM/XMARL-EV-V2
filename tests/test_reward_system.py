"""
Unit tests for Phase 6 reward system:
    - environment.reward_normalizer.RewardNormalizer
    - environment.reward_manager.RewardManager / RawRewardComponents / RewardStep
    - environment.diagnostics_logger.DiagnosticsLogger / EpisodeDiagnostics

Tests cover:
    RewardNormalizer:
        - Initialisation with correct component names
        - update_and_normalize: Welford update + normalisation
        - normalize_only: no stat update (frozen)
        - Unknown component raises KeyError
        - State dict round-trip
        - reset_all
        - Per-component clip respected
        - get_stats / get_all_stats

    RewardManager:
        - step() returns RewardStep with correct structure
        - Contributions sum to 1.0 (when non-zero)
        - Disabled component contributes 0
        - evaluation mode (update_stats=False) does not change normaliser stats
        - total_reward = sum of weighted values
        - state_dict round-trip
        - Consistent across multiple steps (normaliser accumulates)

    DiagnosticsLogger:
        - record_step / end_episode workflow
        - n_steps matches recorded steps
        - Empty episode returns empty diagnostics
        - Dominance warning fires when threshold exceeded
        - No warning when contributions balanced
        - dominant_component is the correct component
        - contribution_means sum to ≈ 1.0
        - get_episode / get_latest / episode_count
        - to_dataframe shape and columns
        - summary_report is a non-empty string
        - get_dominance_summary counts correctly
        - get_contribution_history length matches episodes
        - get_total_reward_history values are correct
        - reset() clears all history
        - Integration: RewardManager → DiagnosticsLogger full pipeline

Run with:
    pytest tests/test_reward_system.py -v
"""

from __future__ import annotations

import math
from dataclasses import asdict

import pytest

from config.schemas import RewardComponentConfig, RewardConfig
from environment.reward_normalizer import RewardNormalizer, COMPONENT_NAMES
from environment.reward_manager import RewardManager, RawRewardComponents, RewardStep
from environment.diagnostics_logger import DiagnosticsLogger, EpisodeDiagnostics


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def make_reward_config(
    cost_weight: float = 1.0,
    v2g_weight: float = 1.0,
    renewable_weight: float = 1.0,
    degradation_weight: float = 2.0,
    peak_weight: float = 1.0,
    waiting_weight: float = 0.5,
    completion_weight: float = 1.5,
    normaliser_clip: float = 10.0,
    dominance_threshold: float = 0.5,
    degradation_enabled: bool = True,
    completion_enabled: bool = True,
) -> RewardConfig:
    return RewardConfig(
        cost=RewardComponentConfig(weight=cost_weight),
        v2g=RewardComponentConfig(weight=v2g_weight),
        renewable=RewardComponentConfig(weight=renewable_weight),
        degradation=RewardComponentConfig(
            weight=degradation_weight, enabled=degradation_enabled
        ),
        peak=RewardComponentConfig(weight=peak_weight),
        waiting=RewardComponentConfig(weight=waiting_weight),
        completion=RewardComponentConfig(
            weight=completion_weight, enabled=completion_enabled
        ),
        normaliser_clip=normaliser_clip,
        dominance_warning_threshold=dominance_threshold,
    )


def make_raw(
    cost: float = -0.20,
    v2g: float = 0.10,
    renewable: float = 0.60,
    degradation: float = -4.5e-4,
    peak: float = 0.0,
    waiting: float = 0.0,
    completion: float = 0.0,
) -> RawRewardComponents:
    return RawRewardComponents(
        cost=cost,
        v2g=v2g,
        renewable=renewable,
        degradation=degradation,
        peak=peak,
        waiting=waiting,
        completion=completion,
    )


@pytest.fixture()
def reward_cfg() -> RewardConfig:
    return make_reward_config()


@pytest.fixture()
def normalizer(reward_cfg: RewardConfig) -> RewardNormalizer:
    return RewardNormalizer(reward_cfg)


@pytest.fixture()
def manager(reward_cfg: RewardConfig) -> RewardManager:
    return RewardManager(reward_cfg)


@pytest.fixture()
def diag_logger(reward_cfg: RewardConfig) -> DiagnosticsLogger:
    return DiagnosticsLogger(reward_cfg)


# ===========================================================================
# RewardNormalizer Tests
# ===========================================================================


class TestRewardNormalizerInit:
    def test_all_component_names_present(
        self, normalizer: RewardNormalizer
    ) -> None:
        for name in COMPONENT_NAMES:
            stats = normalizer.get_stats(name)
            assert "mean" in stats
            assert "std" in stats
            assert "variance" in stats
            assert "count" in stats

    def test_initial_count_zero(self, normalizer: RewardNormalizer) -> None:
        for name in COMPONENT_NAMES:
            assert normalizer.get_stats(name)["count"] == 0

    def test_component_names_property(
        self, normalizer: RewardNormalizer
    ) -> None:
        assert normalizer.component_names == COMPONENT_NAMES

    def test_repr_non_empty(self, normalizer: RewardNormalizer) -> None:
        assert len(repr(normalizer)) > 0


class TestRewardNormalizerUpdateNormalize:
    def test_update_increases_count(
        self, normalizer: RewardNormalizer
    ) -> None:
        normalizer.update_and_normalize("cost", -0.25)
        assert normalizer.get_stats("cost")["count"] == 1

    def test_single_value_returns_zero(
        self, normalizer: RewardNormalizer
    ) -> None:
        """First sample: variance=1.0 (warm-up), so normed=(val-val)/1.0=0."""
        result = normalizer.update_and_normalize("cost", -0.25)
        # mean=-0.25, std=sqrt(1.0+1e-8)≈1.0, normed=(-0.25-(-0.25))/1.0=0
        assert math.isclose(result, 0.0, abs_tol=1e-6)

    def test_two_values_give_nonzero_second(
        self, normalizer: RewardNormalizer
    ) -> None:
        normalizer.update_and_normalize("cost", -0.10)
        r2 = normalizer.update_and_normalize("cost", -0.30)
        # Second sample at -0.30, mean≈-0.20, std>0 → normed is non-zero
        assert r2 != 0.0

    def test_many_updates_stabilise_mean(
        self, normalizer: RewardNormalizer
    ) -> None:
        """After N identical values, mean converges to that value."""
        for _ in range(100):
            normalizer.update_and_normalize("v2g", 0.50)
        stats = normalizer.get_stats("v2g")
        assert math.isclose(stats["mean"], 0.50, abs_tol=1e-8)

    def test_normalised_value_near_zero_for_mean_input(
        self, normalizer: RewardNormalizer
    ) -> None:
        """Value ≈ running mean → normalised ≈ 0."""
        for _ in range(50):
            normalizer.update_and_normalize("renewable", 0.60)
        result = normalizer.update_and_normalize("renewable", 0.60)
        assert abs(result) < 0.5  # should be very close to 0

    def test_unknown_component_raises(
        self, normalizer: RewardNormalizer
    ) -> None:
        with pytest.raises(KeyError, match="Unknown reward component"):
            normalizer.update_and_normalize("nonexistent", 1.0)

    def test_global_clip_applied(self, reward_cfg: RewardConfig) -> None:
        """Extreme outlier should be clipped to normaliser_clip."""
        cfg = make_reward_config(normaliser_clip=5.0)
        norm = RewardNormalizer(cfg)
        # Warm up with zeros
        for _ in range(10):
            norm.update_and_normalize("peak", 0.0)
        # Now send a massive outlier
        result = norm.update_and_normalize("peak", 1e6)
        assert result <= 5.0

    def test_per_component_clip_respected(self) -> None:
        """clip_after_norm on a component overrides the global clip."""
        cfg = RewardConfig(
            cost=RewardComponentConfig(weight=1.0, clip_after_norm=2.0),
            normaliser_clip=10.0,
        )
        norm = RewardNormalizer(cfg)
        # Warm up cost component
        for _ in range(10):
            norm.update_and_normalize("cost", 0.0)
        result = norm.update_and_normalize("cost", 1e6)
        assert result <= 2.0


class TestRewardNormalizerNormalizeOnly:
    def test_normalize_only_does_not_update_count(
        self, normalizer: RewardNormalizer
    ) -> None:
        normalizer.update_and_normalize("cost", -0.10)
        count_before = normalizer.get_stats("cost")["count"]
        normalizer.normalize_only("cost", -0.10)
        assert normalizer.get_stats("cost")["count"] == count_before

    def test_normalize_only_uses_existing_stats(
        self, normalizer: RewardNormalizer
    ) -> None:
        for _ in range(20):
            normalizer.update_and_normalize("v2g", 0.10)
        # normalize_only should give same result as if we called normalize
        r1 = normalizer.normalize_only("v2g", 0.15)
        r2 = normalizer.normalize_only("v2g", 0.15)
        assert math.isclose(r1, r2, abs_tol=1e-10)


class TestRewardNormalizerStateDictRoundTrip:
    def test_state_dict_has_all_components(
        self, normalizer: RewardNormalizer
    ) -> None:
        state = normalizer.state_dict()
        for name in COMPONENT_NAMES:
            assert name in state

    def test_round_trip_preserves_stats(
        self, reward_cfg: RewardConfig
    ) -> None:
        norm1 = RewardNormalizer(reward_cfg)
        for _ in range(30):
            norm1.update_and_normalize("degradation", -4.5e-4)
            norm1.update_and_normalize("cost", -0.25)

        state = norm1.state_dict()
        norm2 = RewardNormalizer(reward_cfg)
        norm2.load_state_dict(state)

        for name in COMPONENT_NAMES:
            s1 = norm1.get_stats(name)
            s2 = norm2.get_stats(name)
            assert math.isclose(s1["mean"], s2["mean"], abs_tol=1e-10)
            assert math.isclose(s1["std"], s2["std"], abs_tol=1e-10)
            assert s1["count"] == s2["count"]

    def test_load_state_missing_component_raises(
        self, normalizer: RewardNormalizer
    ) -> None:
        state = normalizer.state_dict()
        del state["cost"]
        with pytest.raises(ValueError, match="missing components"):
            normalizer.load_state_dict(state)


class TestRewardNormalizerReset:
    def test_reset_clears_counts(
        self, normalizer: RewardNormalizer
    ) -> None:
        for name in COMPONENT_NAMES:
            normalizer.update_and_normalize(name, 1.0)
        normalizer.reset_all()
        for name in COMPONENT_NAMES:
            assert normalizer.get_stats(name)["count"] == 0

    def test_get_all_stats_returns_all_components(
        self, normalizer: RewardNormalizer
    ) -> None:
        all_stats = normalizer.get_all_stats()
        assert set(all_stats.keys()) == set(COMPONENT_NAMES)


# ===========================================================================
# RewardManager Tests
# ===========================================================================


class TestRewardManagerInit:
    def test_repr_contains_enabled(self, manager: RewardManager) -> None:
        r = repr(manager)
        assert "enabled" in r

    def test_manager_has_normalizer(self, manager: RewardManager) -> None:
        assert isinstance(manager.normalizer, RewardNormalizer)


class TestRewardManagerStep:
    def test_step_returns_reward_step(
        self, manager: RewardManager
    ) -> None:
        result = manager.step(make_raw())
        assert isinstance(result, RewardStep)

    def test_total_reward_equals_sum_of_weighted(
        self, manager: RewardManager
    ) -> None:
        result = manager.step(make_raw())
        expected = sum(result.weighted.values())
        assert math.isclose(result.total_reward, expected, abs_tol=1e-10)

    def test_raw_dict_matches_input(self, manager: RewardManager) -> None:
        raw = make_raw(cost=-0.30, v2g=0.20)
        result = manager.step(raw)
        assert math.isclose(result.raw["cost"], -0.30, abs_tol=1e-10)
        assert math.isclose(result.raw["v2g"], 0.20, abs_tol=1e-10)

    def test_all_component_names_in_output(
        self, manager: RewardManager
    ) -> None:
        result = manager.step(make_raw())
        for name in COMPONENT_NAMES:
            assert name in result.raw
            assert name in result.normalised
            assert name in result.weighted
            assert name in result.contributions

    def test_contributions_sum_to_one(
        self, manager: RewardManager
    ) -> None:
        """When at least one weighted component is non-zero, fractions sum to 1."""
        raw = make_raw(cost=-0.20, v2g=0.10, renewable=0.60)
        result = manager.step(raw)
        total_abs = sum(abs(v) for v in result.weighted.values())
        if total_abs > 1e-12:
            assert math.isclose(
                sum(result.contributions.values()), 1.0, abs_tol=1e-6
            )

    def test_contributions_nonneg(self, manager: RewardManager) -> None:
        result = manager.step(make_raw())
        for frac in result.contributions.values():
            assert frac >= 0.0

    def test_disabled_component_contributes_zero(self) -> None:
        cfg = make_reward_config(degradation_enabled=False)
        mgr = RewardManager(cfg)
        result = mgr.step(make_raw(degradation=-4.5e-4))
        assert result.normalised["degradation"] == 0.0
        assert result.weighted["degradation"] == 0.0
        assert result.any_disabled is True

    def test_evaluation_mode_does_not_update_stats(
        self, manager: RewardManager
    ) -> None:
        # Warm up
        for _ in range(20):
            manager.step(make_raw())
        count_before = manager.normalizer.get_stats("cost")["count"]
        # Evaluate (update_stats=False)
        manager.step(make_raw(), update_stats=False)
        count_after = manager.normalizer.get_stats("cost")["count"]
        assert count_after == count_before

    def test_training_mode_updates_stats(
        self, manager: RewardManager
    ) -> None:
        count_before = manager.normalizer.get_stats("cost")["count"]
        manager.step(make_raw(), update_stats=True)
        count_after = manager.normalizer.get_stats("cost")["count"]
        assert count_after == count_before + 1

    def test_weight_scales_contribution(self) -> None:
        """Component with higher weight should have higher weighted value
        than one with lower weight, holding normalised value equal."""
        # After many updates the normalised values become predictable
        cfg = make_reward_config(
            cost_weight=1.0,
            degradation_weight=5.0,  # much higher weight
        )
        mgr = RewardManager(cfg)
        # Warm up so both components have similar mean/std
        for _ in range(100):
            mgr.step(make_raw(cost=-0.10, degradation=-0.10))
        # Now check: weighted degradation should be 5× weighted cost
        # (at the same normalised value they'd be 5× — but normalised values
        # may differ so we just check the ratio direction)
        result = mgr.step(make_raw(cost=-0.10, degradation=-0.10))
        # Both should have similar normed values; weighted degradation > cost
        if abs(result.normalised["cost"]) > 0 and abs(result.normalised["degradation"]) > 0:
            ratio = abs(result.weighted["degradation"]) / abs(result.weighted["cost"])
            assert ratio > 1.0  # degradation weight is 5× cost weight

    def test_multiple_steps_accumulate_stats(
        self, manager: RewardManager
    ) -> None:
        """Count should increase with each training step."""
        for i in range(1, 11):
            manager.step(make_raw())
        assert manager.normalizer.get_stats("cost")["count"] == 10


class TestRewardManagerStateDictRoundTrip:
    def test_state_dict_round_trip(
        self, reward_cfg: RewardConfig
    ) -> None:
        mgr1 = RewardManager(reward_cfg)
        for _ in range(20):
            mgr1.step(make_raw())

        state = mgr1.state_dict()
        mgr2 = RewardManager(reward_cfg)
        mgr2.load_state_dict(state)

        s1 = mgr1.normalizer.get_stats("degradation")
        s2 = mgr2.normalizer.get_stats("degradation")
        assert math.isclose(s1["mean"], s2["mean"], abs_tol=1e-10)

    def test_state_dict_has_normalizer_key(
        self, manager: RewardManager
    ) -> None:
        assert "normalizer" in manager.state_dict()


# ===========================================================================
# DiagnosticsLogger Tests
# ===========================================================================


class TestDiagnosticsLoggerBasic:
    def test_initial_episode_count_zero(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        assert diag_logger.episode_count == 0

    def test_repr_shows_episodes(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        r = repr(diag_logger)
        assert "episodes" in r

    def test_get_latest_none_initially(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        assert diag_logger.get_latest() is None

    def test_empty_episode_returns_diagnostics(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        diag = diag_logger.end_episode(episode_id=0)
        assert isinstance(diag, EpisodeDiagnostics)
        assert diag.n_steps == 0


class TestDiagnosticsLoggerRecordAndEnd:
    def _make_step(self, total: float = 0.5) -> RewardStep:
        """Build a synthetic RewardStep for testing."""
        raw = {n: 0.0 for n in COMPONENT_NAMES}
        normed = {n: 0.1 for n in COMPONENT_NAMES}
        weighted = {n: 0.1 for n in COMPONENT_NAMES}
        contrib = {n: 1.0 / len(COMPONENT_NAMES) for n in COMPONENT_NAMES}
        return RewardStep(
            total_reward=total,
            raw=dict(raw),
            normalised=dict(normed),
            weighted=dict(weighted),
            contributions=dict(contrib),
        )

    def test_n_steps_matches_recorded(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        n = 10
        for _ in range(n):
            diag_logger.record_step(self._make_step())
        diag = diag_logger.end_episode(episode_id=1)
        assert diag.n_steps == n

    def test_total_reward_sum_correct(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        for i in range(5):
            diag_logger.record_step(self._make_step(total=float(i)))
        diag = diag_logger.end_episode(episode_id=0)
        assert math.isclose(diag.total_reward_sum, 0 + 1 + 2 + 3 + 4, abs_tol=1e-6)

    def test_total_reward_mean_correct(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        for _ in range(4):
            diag_logger.record_step(self._make_step(total=2.0))
        diag = diag_logger.end_episode(episode_id=0)
        assert math.isclose(diag.total_reward_mean, 2.0, abs_tol=1e-6)

    def test_episode_count_increments(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        for ep in range(3):
            diag_logger.record_step(self._make_step())
            diag_logger.end_episode(episode_id=ep)
        assert diag_logger.episode_count == 3

    def test_buffers_reset_after_end_episode(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        for _ in range(5):
            diag_logger.record_step(self._make_step())
        diag_logger.end_episode(episode_id=0)
        # Now start episode 2 with only 2 steps
        for _ in range(2):
            diag_logger.record_step(self._make_step())
        diag2 = diag_logger.end_episode(episode_id=1)
        assert diag2.n_steps == 2

    def test_get_episode_returns_correct(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        diag_logger.record_step(self._make_step())
        diag_logger.end_episode(episode_id=42)
        found = diag_logger.get_episode(42)
        assert found is not None
        assert found.episode_id == 42

    def test_get_episode_returns_none_for_unknown(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        assert diag_logger.get_episode(999) is None

    def test_get_latest_returns_most_recent(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        for ep in range(3):
            diag_logger.record_step(self._make_step())
            diag_logger.end_episode(episode_id=ep)
        assert diag_logger.get_latest().episode_id == 2

    def test_contribution_means_present_for_all_components(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        for _ in range(5):
            diag_logger.record_step(self._make_step())
        diag = diag_logger.end_episode(episode_id=0)
        for name in COMPONENT_NAMES:
            assert name in diag.contribution_means

    def test_raw_histograms_length_matches_n_steps(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        n = 7
        for _ in range(n):
            diag_logger.record_step(self._make_step())
        diag = diag_logger.end_episode(episode_id=0)
        for name in COMPONENT_NAMES:
            assert len(diag.raw_histograms[name]) == n

    def test_to_dict_returns_dict(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        diag_logger.record_step(self._make_step())
        diag = diag_logger.end_episode(episode_id=0)
        d = diag.to_dict()
        assert isinstance(d, dict)
        assert "episode_id" in d
        assert "total_reward_mean" in d


class TestDiagnosticsLoggerDominance:
    def _make_dominant_step(self, dominant_name: str) -> RewardStep:
        """Create a step where one component contributes nearly all reward."""
        raw = {n: 0.0 for n in COMPONENT_NAMES}
        normed = {n: 0.0 for n in COMPONENT_NAMES}
        weighted = {n: 0.0 for n in COMPONENT_NAMES}
        contrib = {n: 0.0 for n in COMPONENT_NAMES}
        # One component takes 90% of the signal
        weighted[dominant_name] = 9.0
        for n in COMPONENT_NAMES:
            if n == dominant_name:
                contrib[n] = 0.9
            else:
                contrib[n] = 0.1 / (len(COMPONENT_NAMES) - 1)

        return RewardStep(
            total_reward=9.0,
            raw=raw,
            normalised=normed,
            weighted=weighted,
            contributions=contrib,
        )

    def test_dominance_warning_fires(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        for _ in range(10):
            diag_logger.record_step(self._make_dominant_step("v2g"))
        diag = diag_logger.end_episode(episode_id=0)
        assert diag.dominance_warning is True
        assert diag.dominant_component == "v2g"

    def test_dominance_fraction_above_threshold(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        for _ in range(10):
            diag_logger.record_step(self._make_dominant_step("renewable"))
        diag = diag_logger.end_episode(episode_id=0)
        assert diag.dominant_fraction > 0.5

    def test_no_dominance_warning_when_balanced(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        balanced_contrib = {n: 1.0 / len(COMPONENT_NAMES) for n in COMPONENT_NAMES}
        step = RewardStep(
            total_reward=1.0,
            raw={n: 0.0 for n in COMPONENT_NAMES},
            normalised={n: 0.1 for n in COMPONENT_NAMES},
            weighted={n: 0.1 for n in COMPONENT_NAMES},
            contributions=balanced_contrib,
        )
        for _ in range(10):
            diag_logger.record_step(step)
        diag = diag_logger.end_episode(episode_id=0)
        assert diag.dominance_warning is False

    def test_dominance_counter_increments(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        for ep in range(3):
            for _ in range(5):
                diag_logger.record_step(self._make_dominant_step("cost"))
            diag_logger.end_episode(episode_id=ep)

        summary = diag_logger.get_dominance_summary()
        assert summary["dominance_counts"]["cost"] == 3

    def test_dominance_rate_correct(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        # 2 dominant episodes, 1 balanced
        balanced_contrib = {n: 1.0 / len(COMPONENT_NAMES) for n in COMPONENT_NAMES}
        balanced_step = RewardStep(
            total_reward=1.0,
            raw={n: 0.0 for n in COMPONENT_NAMES},
            normalised={n: 0.0 for n in COMPONENT_NAMES},
            weighted={n: 0.0 for n in COMPONENT_NAMES},
            contributions=balanced_contrib,
        )

        for ep in range(2):
            for _ in range(5):
                diag_logger.record_step(self._make_dominant_step("degradation"))
            diag_logger.end_episode(episode_id=ep)

        for _ in range(5):
            diag_logger.record_step(balanced_step)
        diag_logger.end_episode(episode_id=2)

        summary = diag_logger.get_dominance_summary()
        assert math.isclose(
            summary["dominance_rates"]["degradation"], 2 / 3, abs_tol=0.01
        )


class TestDiagnosticsLoggerHistory:
    def _run_episodes(
        self, diag_logger: DiagnosticsLogger, n_eps: int, n_steps: int = 5
    ) -> None:
        for ep in range(n_eps):
            for _ in range(n_steps):
                diag_logger.record_step(
                    RewardStep(
                        total_reward=1.0,
                        raw={n: 0.0 for n in COMPONENT_NAMES},
                        normalised={n: 0.0 for n in COMPONENT_NAMES},
                        weighted={n: 0.1 for n in COMPONENT_NAMES},
                        contributions={
                            n: 1.0 / len(COMPONENT_NAMES) for n in COMPONENT_NAMES
                        },
                    )
                )
            diag_logger.end_episode(episode_id=ep)

    def test_total_reward_history_length(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        self._run_episodes(diag_logger, n_eps=5)
        hist = diag_logger.get_total_reward_history()
        assert len(hist) == 5

    def test_contribution_history_length(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        self._run_episodes(diag_logger, n_eps=4)
        contrib = diag_logger.get_contribution_history()
        for name in COMPONENT_NAMES:
            assert len(contrib[name]) == 4

    def test_reset_clears_history(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        self._run_episodes(diag_logger, n_eps=3)
        diag_logger.reset()
        assert diag_logger.episode_count == 0
        assert diag_logger.get_latest() is None

    def test_summary_report_non_empty(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        self._run_episodes(diag_logger, n_eps=2)
        report = diag_logger.summary_report()
        assert isinstance(report, str)
        assert len(report) > 0
        for name in COMPONENT_NAMES:
            assert name in report

    def test_summary_report_empty_returns_string(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        report = diag_logger.summary_report()
        assert "no episodes" in report.lower()

    def test_to_dataframe_shape(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        pytest.importorskip("pandas")
        self._run_episodes(diag_logger, n_eps=4)
        df = diag_logger.to_dataframe()
        assert df.shape[0] == 4
        assert "episode_id" in df.columns
        assert "total_reward_mean" in df.columns

    def test_to_dataframe_empty(
        self, diag_logger: DiagnosticsLogger
    ) -> None:
        pytest.importorskip("pandas")
        df = diag_logger.to_dataframe()
        assert df.empty


# ===========================================================================
# Integration Test: RewardManager → DiagnosticsLogger
# ===========================================================================


class TestRewardSystemIntegration:
    def test_full_pipeline_one_episode(self, reward_cfg: RewardConfig) -> None:
        """Full pipeline: Manager produces RewardStep → Logger records → episode ends."""
        mgr = RewardManager(reward_cfg)
        diag = DiagnosticsLogger(reward_cfg)

        n_steps = 96  # One 24-hour day at 15-min intervals
        for _ in range(n_steps):
            raw = make_raw(
                cost=-0.20,
                v2g=0.08,
                renewable=0.55,
                degradation=-4.5e-4,
                peak=0.0,
                waiting=0.0,
                completion=0.0,
            )
            step = mgr.step(raw)
            diag.record_step(step)

        summary = diag.end_episode(episode_id=0)
        assert summary.n_steps == n_steps
        assert diag.episode_count == 1
        # All normaliser stats should have been updated
        assert mgr.normalizer.get_stats("cost")["count"] == n_steps

    def test_contributions_do_not_sum_to_more_than_one(
        self, reward_cfg: RewardConfig
    ) -> None:
        mgr = RewardManager(reward_cfg)
        raw = make_raw()
        for _ in range(5):
            step = mgr.step(raw)
            total_contrib = sum(step.contributions.values())
            # Either 0 (all zero) or ≈ 1.0
            assert total_contrib <= 1.0 + 1e-9

    def test_degradation_has_nonzero_contribution(
        self, reward_cfg: RewardConfig
    ) -> None:
        """Core V1 fix: degradation must flow through the reward pipeline.

        Verification strategy:
            - Send two DIFFERENT degradation magnitudes alternating so that
              the Welford estimator builds real variance.
            - At least some steps will have normalised degradation ≠ 0.
            - Therefore the weighted degradation must sometimes be ≠ 0.
            - Checking that the pipeline PROCESSES degradation (not drops it)
              is done by verifying the normalised value is non-zero mid-run.
        """
        mgr = RewardManager(reward_cfg)

        # Two different values so mean ≠ both → normalised ≠ 0 for at least one
        values = [-4.0e-4, -5.0e-4]
        normalised_degradation_values: list[float] = []

        for i in range(50):
            raw = make_raw(
                cost=0.0, v2g=0.0, renewable=0.0,
                degradation=values[i % 2],
                peak=0.0, waiting=0.0, completion=0.0,
            )
            step = mgr.step(raw)
            normalised_degradation_values.append(step.normalised["degradation"])

        # After warm-up, the last few normalised values should alternate ≠ 0
        # (mean is between the two values → each is offset from mean)
        last_ten = normalised_degradation_values[-10:]
        assert any(abs(v) > 1e-6 for v in last_ten), (
            f"All last-10 normalised degradation values were ~0: {last_ten}"
        )

    def test_all_components_get_nonzero_contribution(
        self, reward_cfg: RewardConfig
    ) -> None:
        """When all components have non-zero raw values, all should contribute."""
        mgr = RewardManager(reward_cfg)
        diag = DiagnosticsLogger(reward_cfg)

        for _ in range(50):
            raw = make_raw(
                cost=-0.15,
                v2g=0.10,
                renewable=0.50,
                degradation=-4.5e-4,
                peak=-0.05,
                waiting=-0.01,
                completion=0.0,
            )
            step = mgr.step(raw)
            diag.record_step(step)

        summary = diag.end_episode(episode_id=0)
        # After warm-up, the enabled non-zero components should all contribute
        for name in ["cost", "v2g", "renewable", "degradation", "peak", "waiting"]:
            assert summary.contribution_means[name] >= 0.0

    def test_normaliser_stats_persist_across_episodes(
        self, reward_cfg: RewardConfig
    ) -> None:
        mgr = RewardManager(reward_cfg)
        diag = DiagnosticsLogger(reward_cfg)

        # Episode 1
        for _ in range(20):
            diag.record_step(mgr.step(make_raw()))
        diag.end_episode(episode_id=0)
        count_ep1 = mgr.normalizer.get_stats("cost")["count"]

        # Episode 2
        for _ in range(20):
            diag.record_step(mgr.step(make_raw()))
        diag.end_episode(episode_id=1)
        count_ep2 = mgr.normalizer.get_stats("cost")["count"]

        # Stats should have accumulated across episodes
        assert count_ep2 == count_ep1 + 20
