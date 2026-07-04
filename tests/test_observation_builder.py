"""
Unit tests for environment.observation_builder.ObservationBuilder.

Tests cover:
    - Initialisation: correct obs_dim for each config combination
    - Feature names: correct length, correct order, no duplicates
    - Time encoding: sinusoidal vs raw fraction, periodicity
    - EV state features: SOC clipping, deficit computation, remaining time
    - Price features: normalisation, buy > sell ordering preserved
    - Power features: normalisation, zero power edge case
    - PV features: fraction in [0,1], zero PV, over-peak clipping
    - BESS features: SOC in [0,1]
    - Degradation features: all 6 present, ranges, missing key raises
    - build_zero: shape and dtype
    - build: correct shape, dtype float32, values in clip range
    - get_feature_index: correct index, KeyError on unknown
    - describe: non-empty string
    - Config ablation: disabling degradation / PV / BESS reduces obs_dim
    - Edge cases: timestep=0, timestep=T-1, all zeros, extreme values

Run with:
    pytest tests/test_observation_builder.py -v
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from config.schemas import (
    BatteryConfig,
    BESSConfig,
    ChargingStationConfig,
    EnvConfig,
    ObservationConfig,
)
from environment.observation_builder import ObservationBuilder, ObservationInput


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------


def make_env_config(
    num_stations: int = 1,
    episode_length_hours: int = 24,
    timestep_minutes: int = 15,
    max_charge_kw: float = 22.0,
    max_discharge_kw: float = 11.0,
    pv_peak_kw: float = 50.0,
    eol_soh_threshold: float = 0.8,
    max_cycles: int = 500,
) -> EnvConfig:
    """Build a minimal EnvConfig for testing."""
    return EnvConfig(
        battery=BatteryConfig(
            eol_soh_threshold=eol_soh_threshold,
            max_cycles=max_cycles,
        ),
        bess=BESSConfig(),
        charging_station=ChargingStationConfig(
            num_stations=num_stations,
            max_charge_power_kw=max_charge_kw,
            max_discharge_power_kw=max_discharge_kw,
            episode_length_hours=episode_length_hours,
            timestep_minutes=timestep_minutes,
        ),
        observation=ObservationConfig(),
        pv_peak_kw=pv_peak_kw,
    )


def make_obs_config(
    obs_clip_range: float = 10.0,
    use_time_encoding: bool = True,
    include_pv_features: bool = True,
    include_bess_features: bool = True,
    include_degradation_features: bool = True,
) -> ObservationConfig:
    """Build an ObservationConfig for testing."""
    return ObservationConfig(
        obs_clip_range=obs_clip_range,
        use_time_encoding=use_time_encoding,
        include_pv_features=include_pv_features,
        include_bess_features=include_bess_features,
        include_degradation_features=include_degradation_features,
    )


def make_degradation_features(
    soh: float = 0.95,
    soh_loss_episode: float = 0.002,
    equiv_cycles: float = 5.0,
    degradation_rate: float = 0.003,
    eol_proximity: float = 0.75,
    cycle_fraction: float = 0.01,
) -> dict[str, float]:
    """Build a complete degradation_features dict."""
    return {
        "soh": soh,
        "soh_loss_episode": soh_loss_episode,
        "equiv_cycles": equiv_cycles,
        "degradation_rate": degradation_rate,
        "eol_proximity": eol_proximity,
        "cycle_fraction": cycle_fraction,
    }


def make_obs_input(
    timestep: int = 10,
    soc: float = 0.4,
    required_soc: float = 0.8,
    remaining_steps: int = 40,
    buy_price: float = 0.28,
    sell_price: float = 0.08,
    charging_power_kw: float = 11.0,
    discharging_power_kw: float = 0.0,
    prev_action: float = 0.5,
    prev_reward: float = -0.1,
    pv_kw: float = 15.0,
    bess_soc: float = 0.6,
    degradation_features: dict | None = None,
) -> ObservationInput:
    """Build a standard ObservationInput for testing."""
    if degradation_features is None:
        degradation_features = make_degradation_features()
    return ObservationInput(
        timestep=timestep,
        soc=soc,
        required_soc=required_soc,
        remaining_steps=remaining_steps,
        buy_price=buy_price,
        sell_price=sell_price,
        charging_power_kw=charging_power_kw,
        discharging_power_kw=discharging_power_kw,
        prev_action=prev_action,
        prev_reward=prev_reward,
        pv_kw=pv_kw,
        bess_soc=bess_soc,
        degradation_features=degradation_features,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def env_cfg() -> EnvConfig:
    """Standard EnvConfig: 24-hour episode, 15-min steps (96 steps)."""
    return make_env_config()


@pytest.fixture()
def obs_cfg() -> ObservationConfig:
    """All features enabled, sinusoidal time, clip=10."""
    return make_obs_config()


@pytest.fixture()
def builder(obs_cfg: ObservationConfig, env_cfg: EnvConfig) -> ObservationBuilder:
    """Full-featured builder."""
    return ObservationBuilder(obs_cfg, env_cfg)


@pytest.fixture()
def obs_input() -> ObservationInput:
    """Standard mid-episode observation input."""
    return make_obs_input()


# ===========================================================================
# Initialisation
# ===========================================================================


class TestInitialisation:
    def test_obs_dim_all_features_enabled(
        self, builder: ObservationBuilder
    ) -> None:
        """All features: 2(time)+6(ev)+2(price)+2(power)+1(pv)+1(bess)+6(deg)=20."""
        assert builder.obs_dim == 20

    def test_obs_dim_no_degradation(self, env_cfg: EnvConfig) -> None:
        cfg = make_obs_config(include_degradation_features=False)
        b = ObservationBuilder(cfg, env_cfg)
        assert b.obs_dim == 14  # 20 - 6

    def test_obs_dim_no_pv(self, env_cfg: EnvConfig) -> None:
        cfg = make_obs_config(include_pv_features=False)
        b = ObservationBuilder(cfg, env_cfg)
        assert b.obs_dim == 19  # 20 - 1

    def test_obs_dim_no_bess(self, env_cfg: EnvConfig) -> None:
        cfg = make_obs_config(include_bess_features=False)
        b = ObservationBuilder(cfg, env_cfg)
        assert b.obs_dim == 19  # 20 - 1

    def test_obs_dim_raw_time(self, env_cfg: EnvConfig) -> None:
        """Raw time fraction = 1 feature instead of 2."""
        cfg = make_obs_config(use_time_encoding=False)
        b = ObservationBuilder(cfg, env_cfg)
        assert b.obs_dim == 19  # 20 - 1

    def test_obs_dim_minimal(self, env_cfg: EnvConfig) -> None:
        """Minimal: raw time, no PV, no BESS, no degradation."""
        cfg = make_obs_config(
            use_time_encoding=False,
            include_pv_features=False,
            include_bess_features=False,
            include_degradation_features=False,
        )
        b = ObservationBuilder(cfg, env_cfg)
        # 1(time)+6(ev)+2(price)+2(power) = 11
        assert b.obs_dim == 11

    def test_repr_contains_dim(self, builder: ObservationBuilder) -> None:
        r = repr(builder)
        assert "obs_dim" in r
        assert "20" in r


# ===========================================================================
# Feature Names
# ===========================================================================


class TestFeatureNames:
    def test_feature_names_length_matches_obs_dim(
        self, builder: ObservationBuilder
    ) -> None:
        assert len(builder.feature_names) == builder.obs_dim

    def test_feature_names_no_duplicates(
        self, builder: ObservationBuilder
    ) -> None:
        names = builder.feature_names
        assert len(names) == len(set(names)), f"Duplicates found: {names}"

    def test_feature_names_starts_with_time(
        self, builder: ObservationBuilder
    ) -> None:
        names = builder.feature_names
        assert names[0] == "time_sin"
        assert names[1] == "time_cos"

    def test_feature_names_raw_time(self, env_cfg: EnvConfig) -> None:
        cfg = make_obs_config(use_time_encoding=False)
        b = ObservationBuilder(cfg, env_cfg)
        assert b.feature_names[0] == "time_frac"

    def test_degradation_names_present_when_enabled(
        self, builder: ObservationBuilder
    ) -> None:
        names = builder.feature_names
        for n in [
            "battery_soh",
            "battery_soh_deficit",
            "battery_soh_loss_episode",
            "battery_degradation_rate",
            "battery_eol_proximity",
            "battery_cycle_fraction",
        ]:
            assert n in names, f"Missing: {n}"

    def test_degradation_names_absent_when_disabled(
        self, env_cfg: EnvConfig
    ) -> None:
        cfg = make_obs_config(include_degradation_features=False)
        b = ObservationBuilder(cfg, env_cfg)
        for n in ["battery_soh", "battery_soh_deficit"]:
            assert n not in b.feature_names

    def test_pv_name_present_when_enabled(
        self, builder: ObservationBuilder
    ) -> None:
        assert "pv_generation_frac" in builder.feature_names

    def test_pv_name_absent_when_disabled(self, env_cfg: EnvConfig) -> None:
        cfg = make_obs_config(include_pv_features=False)
        b = ObservationBuilder(cfg, env_cfg)
        assert "pv_generation_frac" not in b.feature_names

    def test_feature_names_returns_copy(
        self, builder: ObservationBuilder
    ) -> None:
        """Mutating the returned list must not affect the builder."""
        names1 = builder.feature_names
        names1.append("hacked_feature")
        names2 = builder.feature_names
        assert "hacked_feature" not in names2


# ===========================================================================
# Time Encoding
# ===========================================================================


class TestTimeEncoding:
    def test_sin_cos_at_timestep_zero(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(timestep=0)
        obs = builder.build(inp)
        names = builder.feature_names
        sin_idx = names.index("time_sin")
        cos_idx = names.index("time_cos")
        # t=0 → phase=0 → sin=0, cos=1
        assert math.isclose(obs[sin_idx], 0.0, abs_tol=1e-5)
        assert math.isclose(obs[cos_idx], 1.0, abs_tol=1e-5)

    def test_sin_cos_periodicity(self, env_cfg: EnvConfig) -> None:
        """t=0 and t=T must give the same encoding (periodicity)."""
        cfg = make_obs_config()
        b = ObservationBuilder(cfg, env_cfg)
        T = env_cfg.charging_station.steps_per_episode

        inp0 = make_obs_input(timestep=0)
        inpT = make_obs_input(timestep=T)

        obs0 = b.build(inp0)
        obsT = b.build(inpT)

        sin_idx = b.feature_names.index("time_sin")
        cos_idx = b.feature_names.index("time_cos")

        assert math.isclose(obs0[sin_idx], obsT[sin_idx], abs_tol=1e-5)
        assert math.isclose(obs0[cos_idx], obsT[cos_idx], abs_tol=1e-5)

    def test_sin_cos_values_in_neg1_to_1(
        self, builder: ObservationBuilder
    ) -> None:
        for t in range(0, 100, 10):
            inp = make_obs_input(timestep=t)
            obs = builder.build(inp)
            idx_sin = builder.feature_names.index("time_sin")
            idx_cos = builder.feature_names.index("time_cos")
            assert -1.0 <= obs[idx_sin] <= 1.0
            assert -1.0 <= obs[idx_cos] <= 1.0

    def test_raw_time_frac_at_zero(self, env_cfg: EnvConfig) -> None:
        cfg = make_obs_config(use_time_encoding=False)
        b = ObservationBuilder(cfg, env_cfg)
        inp = make_obs_input(timestep=0)
        obs = b.build(inp)
        assert math.isclose(obs[0], 0.0, abs_tol=1e-6)

    def test_raw_time_frac_at_half_episode(self, env_cfg: EnvConfig) -> None:
        cfg = make_obs_config(use_time_encoding=False)
        b = ObservationBuilder(cfg, env_cfg)
        T = env_cfg.charging_station.steps_per_episode
        inp = make_obs_input(timestep=T // 2)
        obs = b.build(inp)
        assert math.isclose(obs[0], 0.5, abs_tol=1e-4)


# ===========================================================================
# EV State Features
# ===========================================================================


class TestEVStateFeatures:
    def test_soc_in_obs(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(soc=0.4)
        obs = builder.build(inp)
        idx = builder.get_feature_index("soc")
        assert math.isclose(obs[idx], 0.4, abs_tol=1e-6)

    def test_soc_clipped_above_one(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(soc=1.5)
        obs = builder.build(inp)
        idx = builder.get_feature_index("soc")
        assert obs[idx] <= 1.0

    def test_soc_clipped_below_zero(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(soc=-0.1)
        obs = builder.build(inp)
        idx = builder.get_feature_index("soc")
        assert obs[idx] >= 0.0

    def test_soc_deficit_positive_when_soc_below_required(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(soc=0.3, required_soc=0.8)
        obs = builder.build(inp)
        idx = builder.get_feature_index("soc_deficit")
        assert obs[idx] > 0.0

    def test_soc_deficit_zero_when_soc_meets_required(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(soc=0.9, required_soc=0.8)
        obs = builder.build(inp)
        idx = builder.get_feature_index("soc_deficit")
        assert obs[idx] == pytest.approx(0.0, abs=1e-6)

    def test_soc_deficit_value_correct(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(soc=0.5, required_soc=0.8)
        obs = builder.build(inp)
        idx = builder.get_feature_index("soc_deficit")
        assert math.isclose(obs[idx], 0.3, abs_tol=1e-5)

    def test_remaining_time_frac_zero_at_end(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(remaining_steps=0)
        obs = builder.build(inp)
        idx = builder.get_feature_index("remaining_time_frac")
        assert obs[idx] == pytest.approx(0.0, abs=1e-6)

    def test_remaining_time_frac_correct(
        self, builder: ObservationBuilder, env_cfg: EnvConfig
    ) -> None:
        T = env_cfg.charging_station.steps_per_episode
        remaining = T // 4
        inp = make_obs_input(remaining_steps=remaining)
        obs = builder.build(inp)
        idx = builder.get_feature_index("remaining_time_frac")
        expected = remaining / T
        assert math.isclose(obs[idx], expected, rel_tol=1e-4)

    def test_prev_action_clipped_to_neg1_to_1(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(prev_action=5.0)
        obs = builder.build(inp)
        idx = builder.get_feature_index("prev_action")
        assert obs[idx] <= 1.0

    def test_prev_reward_present(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(prev_reward=-2.5)
        obs = builder.build(inp)
        idx = builder.get_feature_index("prev_reward")
        # clipped to [-10, 10] by global clip
        assert -10.0 <= obs[idx] <= 10.0


# ===========================================================================
# Price Features
# ===========================================================================


class TestPriceFeatures:
    def test_buy_price_norm_between_0_and_1(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(buy_price=0.28)
        obs = builder.build(inp)
        idx = builder.get_feature_index("buy_price_norm")
        assert 0.0 <= obs[idx] <= 1.0

    def test_buy_exceeds_sell(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(buy_price=0.30, sell_price=0.08)
        obs = builder.build(inp)
        buy_idx = builder.get_feature_index("buy_price_norm")
        sell_idx = builder.get_feature_index("sell_price_norm")
        assert obs[buy_idx] > obs[sell_idx]

    def test_zero_price(self, builder: ObservationBuilder) -> None:
        inp = make_obs_input(buy_price=0.0, sell_price=0.0)
        obs = builder.build(inp)
        buy_idx = builder.get_feature_index("buy_price_norm")
        sell_idx = builder.get_feature_index("sell_price_norm")
        assert obs[buy_idx] == pytest.approx(0.0, abs=1e-6)
        assert obs[sell_idx] == pytest.approx(0.0, abs=1e-6)

    def test_extreme_price_clipped(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(buy_price=100.0, sell_price=100.0)
        obs = builder.build(inp)
        buy_idx = builder.get_feature_index("buy_price_norm")
        assert obs[buy_idx] <= 1.0


# ===========================================================================
# Power Features
# ===========================================================================


class TestPowerFeatures:
    def test_charging_power_norm_at_max(
        self, builder: ObservationBuilder, env_cfg: EnvConfig
    ) -> None:
        max_kw = env_cfg.charging_station.max_charge_power_kw
        inp = make_obs_input(charging_power_kw=max_kw, discharging_power_kw=0.0)
        obs = builder.build(inp)
        idx = builder.get_feature_index("charging_power_norm")
        assert math.isclose(obs[idx], 1.0, abs_tol=1e-5)

    def test_discharging_power_norm_at_max(
        self, builder: ObservationBuilder, env_cfg: EnvConfig
    ) -> None:
        max_kw = env_cfg.charging_station.max_discharge_power_kw
        inp = make_obs_input(charging_power_kw=0.0, discharging_power_kw=max_kw)
        obs = builder.build(inp)
        idx = builder.get_feature_index("discharging_power_norm")
        assert math.isclose(obs[idx], 1.0, abs_tol=1e-5)

    def test_zero_power(self, builder: ObservationBuilder) -> None:
        inp = make_obs_input(charging_power_kw=0.0, discharging_power_kw=0.0)
        obs = builder.build(inp)
        c_idx = builder.get_feature_index("charging_power_norm")
        d_idx = builder.get_feature_index("discharging_power_norm")
        assert obs[c_idx] == pytest.approx(0.0, abs=1e-6)
        assert obs[d_idx] == pytest.approx(0.0, abs=1e-6)


# ===========================================================================
# PV Features
# ===========================================================================


class TestPVFeatures:
    def test_pv_frac_at_peak(
        self, builder: ObservationBuilder, env_cfg: EnvConfig
    ) -> None:
        inp = make_obs_input(pv_kw=env_cfg.pv_peak_kw)
        obs = builder.build(inp)
        idx = builder.get_feature_index("pv_generation_frac")
        assert math.isclose(obs[idx], 1.0, abs_tol=1e-5)

    def test_pv_zero(self, builder: ObservationBuilder) -> None:
        inp = make_obs_input(pv_kw=0.0)
        obs = builder.build(inp)
        idx = builder.get_feature_index("pv_generation_frac")
        assert obs[idx] == pytest.approx(0.0, abs=1e-6)

    def test_pv_over_peak_clipped(
        self, builder: ObservationBuilder, env_cfg: EnvConfig
    ) -> None:
        inp = make_obs_input(pv_kw=env_cfg.pv_peak_kw * 2)
        obs = builder.build(inp)
        idx = builder.get_feature_index("pv_generation_frac")
        assert obs[idx] <= 1.0

    def test_pv_absent_when_disabled(self, env_cfg: EnvConfig) -> None:
        cfg = make_obs_config(include_pv_features=False)
        b = ObservationBuilder(cfg, env_cfg)
        with pytest.raises(KeyError):
            b.get_feature_index("pv_generation_frac")


# ===========================================================================
# BESS Features
# ===========================================================================


class TestBESSFeatures:
    def test_bess_soc_in_range(self, builder: ObservationBuilder) -> None:
        inp = make_obs_input(bess_soc=0.65)
        obs = builder.build(inp)
        idx = builder.get_feature_index("bess_soc")
        assert math.isclose(obs[idx], 0.65, abs_tol=1e-5)

    def test_bess_soc_clipped(self, builder: ObservationBuilder) -> None:
        inp = make_obs_input(bess_soc=1.5)
        obs = builder.build(inp)
        idx = builder.get_feature_index("bess_soc")
        assert obs[idx] <= 1.0

    def test_bess_absent_when_disabled(self, env_cfg: EnvConfig) -> None:
        cfg = make_obs_config(include_bess_features=False)
        b = ObservationBuilder(cfg, env_cfg)
        with pytest.raises(KeyError):
            b.get_feature_index("bess_soc")


# ===========================================================================
# Degradation Features
# ===========================================================================


class TestDegradationFeatures:
    def test_soh_matches_input(self, builder: ObservationBuilder) -> None:
        df = make_degradation_features(soh=0.88)
        inp = make_obs_input(degradation_features=df)
        obs = builder.build(inp)
        idx = builder.get_feature_index("battery_soh")
        assert math.isclose(obs[idx], 0.88, abs_tol=1e-5)

    def test_soh_deficit_correct(self, builder: ObservationBuilder) -> None:
        """soh=0.85, eol_threshold=0.8 → soh_deficit=(1-0.85)/(1-0.8)=0.75."""
        df = make_degradation_features(soh=0.85)
        inp = make_obs_input(degradation_features=df)
        obs = builder.build(inp)
        idx = builder.get_feature_index("battery_soh_deficit")
        expected = (1.0 - 0.85) / (1.0 - 0.8)
        assert math.isclose(obs[idx], expected, abs_tol=1e-5)

    def test_soh_deficit_zero_for_new_battery(
        self, builder: ObservationBuilder
    ) -> None:
        df = make_degradation_features(soh=1.0)
        inp = make_obs_input(degradation_features=df)
        obs = builder.build(inp)
        idx = builder.get_feature_index("battery_soh_deficit")
        assert obs[idx] == pytest.approx(0.0, abs=1e-6)

    def test_soh_deficit_one_at_eol(self, builder: ObservationBuilder) -> None:
        df = make_degradation_features(soh=0.8, eol_proximity=0.0)
        inp = make_obs_input(degradation_features=df)
        obs = builder.build(inp)
        idx = builder.get_feature_index("battery_soh_deficit")
        assert obs[idx] == pytest.approx(1.0, abs=1e-5)

    def test_degradation_rate_nonneg(self, builder: ObservationBuilder) -> None:
        df = make_degradation_features(degradation_rate=0.005)
        inp = make_obs_input(degradation_features=df)
        obs = builder.build(inp)
        idx = builder.get_feature_index("battery_degradation_rate")
        assert obs[idx] >= 0.0

    def test_eol_proximity_in_range(self, builder: ObservationBuilder) -> None:
        df = make_degradation_features(eol_proximity=0.6)
        inp = make_obs_input(degradation_features=df)
        obs = builder.build(inp)
        idx = builder.get_feature_index("battery_eol_proximity")
        assert 0.0 <= obs[idx] <= 1.0

    def test_cycle_fraction_in_range(self, builder: ObservationBuilder) -> None:
        df = make_degradation_features(cycle_fraction=0.03)
        inp = make_obs_input(degradation_features=df)
        obs = builder.build(inp)
        idx = builder.get_feature_index("battery_cycle_fraction")
        assert 0.0 <= obs[idx] <= 1.0

    def test_missing_key_raises_value_error(
        self, builder: ObservationBuilder
    ) -> None:
        df = make_degradation_features()
        del df["soh"]
        inp = make_obs_input(degradation_features=df)
        with pytest.raises(ValueError, match="missing required keys"):
            builder.build(inp)

    def test_all_missing_keys_raises(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(degradation_features={})
        with pytest.raises(ValueError, match="missing required keys"):
            builder.build(inp)

    def test_degradation_disabled_no_error_missing_keys(
        self, env_cfg: EnvConfig
    ) -> None:
        """When degradation is disabled, missing keys must not raise."""
        cfg = make_obs_config(include_degradation_features=False)
        b = ObservationBuilder(cfg, env_cfg)
        inp = make_obs_input(degradation_features={})  # empty dict → OK
        obs = b.build(inp)
        assert obs.shape[0] == b.obs_dim


# ===========================================================================
# Build Output Properties
# ===========================================================================


class TestBuildOutput:
    def test_output_shape(self, builder: ObservationBuilder, obs_input: ObservationInput) -> None:
        obs = builder.build(obs_input)
        assert obs.shape == (builder.obs_dim,)

    def test_output_dtype_float32(
        self, builder: ObservationBuilder, obs_input: ObservationInput
    ) -> None:
        obs = builder.build(obs_input)
        assert obs.dtype == np.float32

    def test_output_all_finite(
        self, builder: ObservationBuilder, obs_input: ObservationInput
    ) -> None:
        obs = builder.build(obs_input)
        assert np.all(np.isfinite(obs)), f"Non-finite values: {obs}"

    def test_output_within_clip_range(
        self, builder: ObservationBuilder, obs_input: ObservationInput
    ) -> None:
        obs = builder.build(obs_input)
        assert np.all(obs >= -10.0), f"Below clip: {obs.min()}"
        assert np.all(obs <= 10.0), f"Above clip: {obs.max()}"

    def test_extreme_prev_reward_clipped(
        self, builder: ObservationBuilder
    ) -> None:
        inp = make_obs_input(prev_reward=1e6)
        obs = builder.build(inp)
        assert np.all(obs <= 10.0)

    def test_build_zero_shape(self, builder: ObservationBuilder) -> None:
        z = builder.build_zero()
        assert z.shape == (builder.obs_dim,)

    def test_build_zero_all_zeros(self, builder: ObservationBuilder) -> None:
        z = builder.build_zero()
        assert np.all(z == 0.0)

    def test_build_zero_dtype_float32(self, builder: ObservationBuilder) -> None:
        z = builder.build_zero()
        assert z.dtype == np.float32

    def test_different_soc_gives_different_obs(
        self, builder: ObservationBuilder
    ) -> None:
        inp1 = make_obs_input(soc=0.2)
        inp2 = make_obs_input(soc=0.8)
        obs1 = builder.build(inp1)
        obs2 = builder.build(inp2)
        assert not np.allclose(obs1, obs2)


# ===========================================================================
# Feature Index Lookup
# ===========================================================================


class TestGetFeatureIndex:
    def test_known_feature_returns_correct_index(
        self, builder: ObservationBuilder
    ) -> None:
        idx = builder.get_feature_index("time_sin")
        assert idx == 0
        assert builder.feature_names[idx] == "time_sin"

    def test_index_consistent_with_feature_names(
        self, builder: ObservationBuilder
    ) -> None:
        for i, name in enumerate(builder.feature_names):
            assert builder.get_feature_index(name) == i

    def test_unknown_feature_raises_key_error(
        self, builder: ObservationBuilder
    ) -> None:
        with pytest.raises(KeyError):
            builder.get_feature_index("nonexistent_feature")


# ===========================================================================
# Describe
# ===========================================================================


class TestDescribe:
    def test_describe_returns_string(self, builder: ObservationBuilder) -> None:
        desc = builder.describe()
        assert isinstance(desc, str)
        assert len(desc) > 0

    def test_describe_contains_obs_dim(
        self, builder: ObservationBuilder
    ) -> None:
        desc = builder.describe()
        assert "obs_dim" in desc
        assert str(builder.obs_dim) in desc

    def test_describe_contains_all_feature_names(
        self, builder: ObservationBuilder
    ) -> None:
        desc = builder.describe()
        for name in builder.feature_names:
            assert name in desc, f"Feature '{name}' missing from describe()"


# ===========================================================================
# Ablation Correctness
# ===========================================================================


class TestAblation:
    def test_disabling_pv_removes_one_dim(self, env_cfg: EnvConfig) -> None:
        full_cfg = make_obs_config(include_pv_features=True)
        no_pv_cfg = make_obs_config(include_pv_features=False)
        full_b = ObservationBuilder(full_cfg, env_cfg)
        no_pv_b = ObservationBuilder(no_pv_cfg, env_cfg)
        assert full_b.obs_dim - no_pv_b.obs_dim == 1

    def test_disabling_bess_removes_one_dim(self, env_cfg: EnvConfig) -> None:
        full_cfg = make_obs_config(include_bess_features=True)
        no_bess_cfg = make_obs_config(include_bess_features=False)
        full_b = ObservationBuilder(full_cfg, env_cfg)
        no_bess_b = ObservationBuilder(no_bess_cfg, env_cfg)
        assert full_b.obs_dim - no_bess_b.obs_dim == 1

    def test_disabling_degradation_removes_six_dims(
        self, env_cfg: EnvConfig
    ) -> None:
        full_cfg = make_obs_config(include_degradation_features=True)
        no_deg_cfg = make_obs_config(include_degradation_features=False)
        full_b = ObservationBuilder(full_cfg, env_cfg)
        no_deg_b = ObservationBuilder(no_deg_cfg, env_cfg)
        assert full_b.obs_dim - no_deg_b.obs_dim == 6

    def test_identical_inputs_different_configs_different_dims(
        self, env_cfg: EnvConfig
    ) -> None:
        full_cfg = make_obs_config()
        min_cfg = make_obs_config(
            use_time_encoding=False,
            include_pv_features=False,
            include_bess_features=False,
            include_degradation_features=False,
        )
        full_b = ObservationBuilder(full_cfg, env_cfg)
        min_b = ObservationBuilder(min_cfg, env_cfg)
        assert full_b.obs_dim > min_b.obs_dim


# ===========================================================================
# Edge Cases
# ===========================================================================


class TestEdgeCases:
    def test_timestep_at_episode_end(
        self, builder: ObservationBuilder, env_cfg: EnvConfig
    ) -> None:
        T = env_cfg.charging_station.steps_per_episode - 1
        inp = make_obs_input(timestep=T)
        obs = builder.build(inp)
        assert obs.shape == (builder.obs_dim,)
        assert np.all(np.isfinite(obs))

    def test_all_zeros_input(self, builder: ObservationBuilder) -> None:
        inp = make_obs_input(
            timestep=0,
            soc=0.0,
            required_soc=0.0,
            remaining_steps=0,
            buy_price=0.0,
            sell_price=0.0,
            charging_power_kw=0.0,
            discharging_power_kw=0.0,
            prev_action=0.0,
            prev_reward=0.0,
            pv_kw=0.0,
            bess_soc=0.0,
            degradation_features=make_degradation_features(
                soh=1.0,
                soh_loss_episode=0.0,
                equiv_cycles=0.0,
                degradation_rate=0.0,
                eol_proximity=1.0,
                cycle_fraction=0.0,
            ),
        )
        obs = builder.build(inp)
        assert np.all(np.isfinite(obs))

    def test_all_max_input(self, builder: ObservationBuilder, env_cfg: EnvConfig) -> None:
        T = env_cfg.charging_station.steps_per_episode
        inp = make_obs_input(
            timestep=T,
            soc=1.0,
            required_soc=1.0,
            remaining_steps=T,
            buy_price=2.0,
            sell_price=2.0,
            charging_power_kw=env_cfg.charging_station.max_charge_power_kw,
            discharging_power_kw=env_cfg.charging_station.max_discharge_power_kw,
            prev_action=1.0,
            prev_reward=100.0,
            pv_kw=env_cfg.pv_peak_kw,
            bess_soc=1.0,
            degradation_features=make_degradation_features(
                soh=1.0,
                soh_loss_episode=0.0,
                equiv_cycles=100.0,
                degradation_rate=0.01,
                eol_proximity=1.0,
                cycle_fraction=0.2,
            ),
        )
        obs = builder.build(inp)
        assert np.all(np.isfinite(obs))
        assert np.all(obs <= 10.0)

    def test_builder_is_stateless_across_calls(
        self, builder: ObservationBuilder
    ) -> None:
        """Calling build() twice with same input must give identical results."""
        inp = make_obs_input()
        obs1 = builder.build(inp)
        obs2 = builder.build(inp)
        np.testing.assert_array_equal(obs1, obs2)

    def test_custom_clip_range(self, env_cfg: EnvConfig) -> None:
        cfg = make_obs_config(obs_clip_range=5.0)
        b = ObservationBuilder(cfg, env_cfg)
        inp = make_obs_input(prev_reward=1e6)
        obs = b.build(inp)
        assert np.all(obs <= 5.0)
        assert np.all(obs >= -5.0)
