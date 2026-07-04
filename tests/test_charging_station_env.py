"""
Unit tests for Phase 7: ChargingStationEnvironment.

Tests cover:
    Initialisation:
        - Environment creates with default EnvConfig + RewardConfig
        - n_stations, obs_dim, feature_names match config
        - action/observation space bounds are correct
        - repr is non-empty

    Reset:
        - Returns (observations, infos) tuple
        - Observations dict has one entry per station
        - Each obs is np.ndarray of correct shape and dtype
        - Episode id increments on each reset
        - Timestep resets to 0
        - BESS SOC resets to initial value

    Step:
        - Returns 5-tuple of dicts
        - All dicts have n_stations entries
        - Observations are correct shape
        - Rewards are finite floats
        - Dones and truncated are bools
        - Infos contain expected keys (soc, soh, raw, normalised, etc.)
        - Step before reset raises RuntimeError
        - Step after episode done raises RuntimeError
        - Timestep advances by 1 after each step

    Physics / Constraints:
        - SOC stays within [min_soc, max_soc]
        - Action=0 (idle) gives charge_kw=0, discharge_kw=0
        - Positive action charges (SOC increases or stays)
        - Negative action discharges (SOC decreases or stays)
        - Action clipping: values > 1 are clipped to 1
        - BESS SOC stays within [min_soc, max_soc]

    Full Episode:
        - Can run a complete episode (T steps) without errors
        - Episode done signal at step T
        - Diagnostics logger records the episode
        - Multiple episodes can run consecutively
        - Reward manager normaliser stats accumulate across episodes

    Integration:
        - ObservationBuilder produces valid observations at every step
        - RewardManager produces finite rewards at every step
        - DiagnosticsLogger end_episode is called exactly once per episode
        - feature_names length matches obs_dim
        - Different seeds produce different initial states

    Synthetic Data:
        - use_synthetic_data=True produces valid profiles
        - Prices and PV arrays have correct length (= T)

Run with:
    pytest tests/test_charging_station_env.py -v
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from config.schemas import (
    EnvConfig,
    RewardConfig,
    RewardComponentConfig,
    BatteryConfig,
    BESSConfig,
    ChargingStationConfig,
    ObservationConfig,
)
from environment.charging_station_env import (
    ChargingStationEnvironment,
    StationState,
)


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def make_env_config(
    num_stations: int = 2,
    episode_length_hours: int = 24,
    timestep_minutes: int = 15,
) -> EnvConfig:
    """Create an EnvConfig with specified overrides."""
    return EnvConfig(
        battery=BatteryConfig(),
        bess=BESSConfig(),
        charging_station=ChargingStationConfig(
            num_stations=num_stations,
            episode_length_hours=episode_length_hours,
            timestep_minutes=timestep_minutes,
        ),
        observation=ObservationConfig(),
        seed=42,
    )


def make_reward_config() -> RewardConfig:
    """Create a default RewardConfig for testing."""
    return RewardConfig()


@pytest.fixture()
def env_cfg() -> EnvConfig:
    return make_env_config()


@pytest.fixture()
def reward_cfg() -> RewardConfig:
    return make_reward_config()


@pytest.fixture()
def env(env_cfg: EnvConfig, reward_cfg: RewardConfig) -> ChargingStationEnvironment:
    return ChargingStationEnvironment(
        env_cfg,
        reward_config=reward_cfg,
        use_synthetic_data=True,
    )


@pytest.fixture()
def env_reset(env: ChargingStationEnvironment):
    """Return an environment that has already been reset."""
    env.reset(seed=42)
    return env


def idle_actions(n: int) -> dict[int, float]:
    """Return all-idle actions for n stations."""
    return {i: 0.0 for i in range(n)}


def charge_actions(n: int) -> dict[int, float]:
    """Return full-charge actions for n stations."""
    return {i: 1.0 for i in range(n)}


def discharge_actions(n: int) -> dict[int, float]:
    """Return full-discharge actions for n stations."""
    return {i: -1.0 for i in range(n)}


# ===========================================================================
# Initialisation Tests
# ===========================================================================


class TestEnvInit:
    def test_creates_with_defaults(
        self, env: ChargingStationEnvironment
    ) -> None:
        assert isinstance(env, ChargingStationEnvironment)

    def test_n_stations(self, env: ChargingStationEnvironment) -> None:
        assert env.n_stations == 2

    def test_obs_dim_positive(self, env: ChargingStationEnvironment) -> None:
        assert env.obs_dim > 0

    def test_feature_names_length_matches_obs_dim(
        self, env: ChargingStationEnvironment
    ) -> None:
        assert len(env.feature_names) == env.obs_dim

    def test_action_bounds(self, env: ChargingStationEnvironment) -> None:
        assert env.action_low == -1.0
        assert env.action_high == 1.0

    def test_obs_space_bounds_shape(
        self, env: ChargingStationEnvironment
    ) -> None:
        low, high = env.observation_space_bounds()
        assert low.shape == (env.obs_dim,)
        assert high.shape == (env.obs_dim,)

    def test_repr_non_empty(self, env: ChargingStationEnvironment) -> None:
        r = repr(env)
        assert "ChargingStationEnvironment" in r
        assert "stations" in r

    def test_initial_episode_id(
        self, env: ChargingStationEnvironment
    ) -> None:
        assert env.episode_id == -1

    def test_creates_without_reward_config(
        self, env_cfg: EnvConfig
    ) -> None:
        """If no reward_config is passed, default RewardConfig is used."""
        env = ChargingStationEnvironment(
            env_cfg, use_synthetic_data=True
        )
        assert env.reward_manager is not None


# ===========================================================================
# Reset Tests
# ===========================================================================


class TestEnvReset:
    def test_reset_returns_tuple(
        self, env: ChargingStationEnvironment
    ) -> None:
        result = env.reset(seed=42)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_observations_dict_has_all_stations(
        self, env: ChargingStationEnvironment
    ) -> None:
        obs, info = env.reset(seed=42)
        assert len(obs) == env.n_stations
        for s_id in range(env.n_stations):
            assert s_id in obs

    def test_observation_shape_and_dtype(
        self, env: ChargingStationEnvironment
    ) -> None:
        obs, _ = env.reset(seed=42)
        for s_id in range(env.n_stations):
            assert obs[s_id].shape == (env.obs_dim,)
            assert obs[s_id].dtype == np.float32

    def test_observations_are_finite(
        self, env: ChargingStationEnvironment
    ) -> None:
        obs, _ = env.reset(seed=42)
        for s_id in range(env.n_stations):
            assert np.all(np.isfinite(obs[s_id]))

    def test_episode_id_increments(
        self, env: ChargingStationEnvironment
    ) -> None:
        env.reset(seed=1)
        assert env.episode_id == 0
        env.reset(seed=2)
        assert env.episode_id == 1
        env.reset(seed=3)
        assert env.episode_id == 2

    def test_timestep_resets_to_zero(
        self, env: ChargingStationEnvironment
    ) -> None:
        env.reset(seed=42)
        assert env.timestep == 0

    def test_bess_resets_to_initial(
        self, env: ChargingStationEnvironment
    ) -> None:
        env.reset(seed=42)
        # Step a few times to change BESS SOC
        for _ in range(5):
            env.step(charge_actions(env.n_stations))
        bess_after = env.get_bess_soc()
        # Reset and check BESS is back to initial
        env.reset(seed=42)
        assert math.isclose(env.get_bess_soc(), 0.5, abs_tol=0.01)


# ===========================================================================
# Step Tests
# ===========================================================================


class TestEnvStep:
    def test_step_before_reset_raises(
        self, env: ChargingStationEnvironment
    ) -> None:
        with pytest.raises(RuntimeError, match="reset"):
            env.step(idle_actions(env.n_stations))

    def test_step_returns_5_tuple(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        result = env_reset.step(idle_actions(env_reset.n_stations))
        assert isinstance(result, tuple)
        assert len(result) == 5

    def test_all_dicts_have_n_stations_entries(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        obs, rewards, dones, truncated, infos = env_reset.step(
            idle_actions(env_reset.n_stations)
        )
        n = env_reset.n_stations
        assert len(obs) == n
        assert len(rewards) == n
        assert len(dones) == n
        assert len(truncated) == n
        assert len(infos) == n

    def test_observations_shape_in_step(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        obs, _, _, _, _ = env_reset.step(idle_actions(env_reset.n_stations))
        for s_id in range(env_reset.n_stations):
            assert obs[s_id].shape == (env_reset.obs_dim,)
            assert obs[s_id].dtype == np.float32

    def test_rewards_are_finite(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        _, rewards, _, _, _ = env_reset.step(idle_actions(env_reset.n_stations))
        for r in rewards.values():
            assert math.isfinite(r)

    def test_dones_are_bool(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        _, _, dones, _, _ = env_reset.step(idle_actions(env_reset.n_stations))
        for d in dones.values():
            assert isinstance(d, bool)

    def test_truncated_are_bool(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        _, _, _, truncated, _ = env_reset.step(
            idle_actions(env_reset.n_stations)
        )
        for t in truncated.values():
            assert isinstance(t, bool)

    def test_infos_contain_expected_keys(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        _, _, _, _, infos = env_reset.step(idle_actions(env_reset.n_stations))
        expected_keys = {"raw", "normalised", "weighted", "contributions",
                         "soc", "soh", "charge_kw", "discharge_kw",
                         "remaining_steps", "degradation_cost_usd"}
        for info in infos.values():
            assert expected_keys.issubset(set(info.keys()))

    def test_timestep_advances(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        assert env_reset.timestep == 0
        env_reset.step(idle_actions(env_reset.n_stations))
        assert env_reset.timestep == 1
        env_reset.step(idle_actions(env_reset.n_stations))
        assert env_reset.timestep == 2

    def test_soc_in_info_is_valid(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        _, _, _, _, infos = env_reset.step(idle_actions(env_reset.n_stations))
        for info in infos.values():
            assert 0.0 <= info["soc"] <= 1.0

    def test_soh_in_info_is_valid(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        _, _, _, _, infos = env_reset.step(idle_actions(env_reset.n_stations))
        for info in infos.values():
            assert 0.0 <= info["soh"] <= 1.0

    def test_missing_station_action_defaults_idle(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        """If a station_id is missing from actions dict, default = 0 (idle)."""
        # Only provide action for station 0
        obs, rewards, _, _, infos = env_reset.step({0: 0.5})
        # Station 1 should still get valid output
        assert 1 in obs
        assert 1 in rewards


# ===========================================================================
# Physics / Constraints Tests
# ===========================================================================


class TestEnvPhysics:
    def test_idle_action_no_power(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        _, _, _, _, infos = env_reset.step(idle_actions(env_reset.n_stations))
        for info in infos.values():
            assert info["charge_kw"] == 0.0
            assert info["discharge_kw"] == 0.0

    def test_charge_action_increases_soc(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        """After charging, SOC should be >= initial SOC."""
        # Get initial SOC from station state
        initial_soc = env_reset.get_station_state(0)["soc"]
        env_reset.step(charge_actions(env_reset.n_stations))
        new_soc = env_reset.get_station_state(0)["soc"]
        # SOC should not decrease (may stay same if already at max)
        assert new_soc >= initial_soc - 1e-8

    def test_discharge_action_decreases_soc(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        """After discharging, SOC should be <= initial SOC."""
        initial_soc = env_reset.get_station_state(0)["soc"]
        env_reset.step(discharge_actions(env_reset.n_stations))
        new_soc = env_reset.get_station_state(0)["soc"]
        assert new_soc <= initial_soc + 1e-8

    def test_soc_never_exceeds_bounds(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        """SOC must stay in [min_soc, max_soc] across 20 full-charge steps."""
        for _ in range(20):
            env_reset.step(charge_actions(env_reset.n_stations))
        for s_id in range(env_reset.n_stations):
            soc = env_reset.get_station_state(s_id)["soc"]
            assert 0.0 <= soc <= 1.0

    def test_soc_never_below_zero(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        """SOC must stay >= 0 across 20 full-discharge steps."""
        for _ in range(20):
            env_reset.step(discharge_actions(env_reset.n_stations))
        for s_id in range(env_reset.n_stations):
            soc = env_reset.get_station_state(s_id)["soc"]
            assert soc >= 0.0 - 1e-8

    def test_action_clipping(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        """Actions > 1 or < -1 should be clipped."""
        # These should not raise and should behave like +1 / -1
        env_reset.step({0: 2.0, 1: -3.0})
        s0 = env_reset.get_station_state(0)
        s1 = env_reset.get_station_state(1)
        assert 0.0 <= s0["soc"] <= 1.0
        assert 0.0 <= s1["soc"] <= 1.0

    def test_bess_soc_stays_in_bounds(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        """BESS SOC must stay within its configured bounds across an episode."""
        for _ in range(50):
            env_reset.step(charge_actions(env_reset.n_stations))
        bess_soc = env_reset.get_bess_soc()
        assert 0.0 <= bess_soc <= 1.0


# ===========================================================================
# Full Episode Tests
# ===========================================================================


class TestFullEpisode:
    def test_complete_episode_runs(
        self, env: ChargingStationEnvironment
    ) -> None:
        """A full episode (T steps) runs without error."""
        env.reset(seed=42)
        T = env._T  # type: ignore[attr-defined]
        for t in range(T):
            obs, rewards, dones, truncated, infos = env.step(
                idle_actions(env.n_stations)
            )
            # All obs should be finite
            for o in obs.values():
                assert np.all(np.isfinite(o))
            # All rewards should be finite
            for r in rewards.values():
                assert math.isfinite(r)

    def test_episode_done_at_step_T(
        self, env: ChargingStationEnvironment
    ) -> None:
        """After T steps, the internal done flag should be set."""
        env.reset(seed=42)
        T = env._T  # type: ignore[attr-defined]
        for _ in range(T):
            env.step(idle_actions(env.n_stations))
        assert env._done  # type: ignore[attr-defined]

    def test_step_after_done_raises(
        self, env: ChargingStationEnvironment
    ) -> None:
        """Stepping after episode is done should raise RuntimeError."""
        env.reset(seed=42)
        T = env._T  # type: ignore[attr-defined]
        for _ in range(T):
            env.step(idle_actions(env.n_stations))
        with pytest.raises(RuntimeError, match="done"):
            env.step(idle_actions(env.n_stations))

    def test_diagnostics_records_episode(
        self, env: ChargingStationEnvironment
    ) -> None:
        """DiagnosticsLogger should have 1 episode after a full episode."""
        env.reset(seed=42)
        T = env._T  # type: ignore[attr-defined]
        for _ in range(T):
            env.step(idle_actions(env.n_stations))
        assert env.diagnostics.episode_count == 1

    def test_multiple_episodes(
        self, env: ChargingStationEnvironment
    ) -> None:
        """Multiple consecutive episodes run without error."""
        for ep in range(3):
            env.reset(seed=ep)
            T = env._T  # type: ignore[attr-defined]
            for _ in range(T):
                env.step(idle_actions(env.n_stations))
        assert env.diagnostics.episode_count == 3
        assert env.episode_id == 2

    def test_normaliser_accumulates_across_episodes(
        self, env: ChargingStationEnvironment
    ) -> None:
        """Normaliser stats should grow across episodes."""
        env.reset(seed=42)
        for _ in range(10):
            env.step(charge_actions(env.n_stations))
        count_ep1 = env.reward_manager.normalizer.get_stats("cost")["count"]

        env.reset(seed=43)
        for _ in range(10):
            env.step(charge_actions(env.n_stations))
        count_ep2 = env.reward_manager.normalizer.get_stats("cost")["count"]

        assert count_ep2 > count_ep1


# ===========================================================================
# Station State Tests
# ===========================================================================


class TestStationState:
    def test_get_station_state_returns_dict(
        self, env_reset: ChargingStationEnvironment
    ) -> None:
        state = env_reset.get_station_state(0)
        assert isinstance(state, dict)
        expected_keys = {
            "station_id", "soc", "required_soc", "arrival_step",
            "departure_step", "ev_connected", "episode_energy_kwh",
            "prev_action", "prev_reward", "soh", "equiv_cycles",
        }
        assert expected_keys.issubset(set(state.keys()))

    def test_station_state_before_reset_returns_empty(
        self, env: ChargingStationEnvironment
    ) -> None:
        state = env.get_station_state(0)
        assert state == {}


# ===========================================================================
# Synthetic Data Tests
# ===========================================================================


class TestSyntheticData:
    def test_synthetic_profiles_correct_length(
        self, env: ChargingStationEnvironment
    ) -> None:
        env.reset(seed=42)
        T = env._T  # type: ignore[attr-defined]
        assert len(env._buy_prices) == T  # type: ignore[attr-defined]
        assert len(env._sell_prices) == T  # type: ignore[attr-defined]
        assert len(env._pv_profile) == T  # type: ignore[attr-defined]

    def test_buy_prices_positive(
        self, env: ChargingStationEnvironment
    ) -> None:
        env.reset(seed=42)
        assert np.all(env._buy_prices > 0)  # type: ignore[attr-defined]

    def test_sell_prices_less_than_buy(
        self, env: ChargingStationEnvironment
    ) -> None:
        env.reset(seed=42)
        buy = env._buy_prices  # type: ignore[attr-defined]
        sell = env._sell_prices  # type: ignore[attr-defined]
        assert np.all(sell <= buy + 1e-8)

    def test_pv_profile_bounded(
        self, env: ChargingStationEnvironment
    ) -> None:
        env.reset(seed=42)
        pv = env._pv_profile  # type: ignore[attr-defined]
        assert np.all(pv >= 0.0)
        assert np.all(pv <= 1.0 + 1e-8)


# ===========================================================================
# Seed Reproducibility Tests
# ===========================================================================


class TestSeedReproducibility:
    def test_same_seed_same_initial_obs(
        self, env_cfg: EnvConfig, reward_cfg: RewardConfig
    ) -> None:
        """Same seed should produce identical initial observations."""
        env1 = ChargingStationEnvironment(
            env_cfg, reward_config=reward_cfg, use_synthetic_data=True
        )
        env2 = ChargingStationEnvironment(
            env_cfg, reward_config=reward_cfg, use_synthetic_data=True
        )
        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=42)
        for s_id in range(env1.n_stations):
            np.testing.assert_array_almost_equal(obs1[s_id], obs2[s_id])

    def test_different_seeds_different_obs(
        self, env_cfg: EnvConfig, reward_cfg: RewardConfig
    ) -> None:
        """Different seeds should (very likely) produce different observations."""
        env = ChargingStationEnvironment(
            env_cfg, reward_config=reward_cfg, use_synthetic_data=True
        )
        obs1, _ = env.reset(seed=42)
        obs2, _ = env.reset(seed=999)
        # At least one station should differ (overwhelmingly likely)
        any_diff = any(
            not np.allclose(obs1[s], obs2[s]) for s in range(env.n_stations)
        )
        assert any_diff


# ===========================================================================
# Integration: Mixed Actions Episode
# ===========================================================================


class TestMixedActionsEpisode:
    def test_mixed_actions_no_crash(
        self, env: ChargingStationEnvironment
    ) -> None:
        """Run an episode with varying actions to exercise all code paths."""
        env.reset(seed=42)
        T = env._T  # type: ignore[attr-defined]
        rng = np.random.default_rng(123)

        for t in range(T):
            # Random actions for each station
            actions = {
                s_id: float(rng.uniform(-1, 1))
                for s_id in range(env.n_stations)
            }
            obs, rewards, dones, truncated, infos = env.step(actions)

            for s_id in range(env.n_stations):
                assert np.all(np.isfinite(obs[s_id]))
                assert math.isfinite(rewards[s_id])

        # After T steps the episode should be done
        assert env._done  # type: ignore[attr-defined]

    def test_diagnostics_summary_after_episode(
        self, env: ChargingStationEnvironment
    ) -> None:
        """After a full episode, diagnostics summary_report is non-empty."""
        env.reset(seed=42)
        T = env._T  # type: ignore[attr-defined]
        rng = np.random.default_rng(456)
        for t in range(T):
            actions = {
                s_id: float(rng.uniform(-1, 1))
                for s_id in range(env.n_stations)
            }
            env.step(actions)

        report = env.diagnostics.summary_report()
        assert isinstance(report, str)
        assert "DiagnosticsLogger" in report
class TestRealDataEnvironment:

    def test_environment_with_real_data(self, env_cfg, reward_cfg):

        env = ChargingStationEnvironment(
            env_cfg,
            reward_config=reward_cfg,
            use_synthetic_data=False,
        )

        obs, info = env.reset(seed=42)

        assert len(obs) == env.n_stations

        assert len(env._buy_prices) == env._T
        assert len(env._sell_prices) == env._T
        assert len(env._pv_profile) == env._T

        for s in obs.values():
            assert np.all(np.isfinite(s))