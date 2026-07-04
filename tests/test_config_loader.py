"""
Unit tests for utils.config_loader and config.schemas.

Tests cover:
- Loading individual YAML config files into typed dataclasses
- Default values when fields are missing from YAML
- Deep-merge override behaviour
- Schema validation (__post_init__ validators)
- Invalid config values raise ValueError
- load_all() returns a complete XMARLConfig

Run with:
    pytest tests/test_config_loader.py -v
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml

from config.schemas import (
    AgentConfig,
    BatteryConfig,
    EnvConfig,
    PPOConfig,
    RewardConfig,
    TrainingConfig,
    XMARLConfig,
)
from utils.config_loader import ConfigLoader


# ---------------------------------------------------------------------------
# Fixture: write a temporary config directory with minimal YAML files
# ---------------------------------------------------------------------------


@pytest.fixture()
def minimal_config_dir(tmp_path: Path) -> Path:
    """Create a minimal but valid config directory in a temp location."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()

    # Minimal env_config.yaml — only override a few values
    (config_dir / "env_config.yaml").write_text(
        "battery:\n  alpha: 0.004\npv_peak_kw: 30.0\n"
    )
    # Minimal agent_config.yaml
    (config_dir / "agent_config.yaml").write_text(
        "action_space_type: 'continuous'\n"
    )
    # Minimal reward_config.yaml
    (config_dir / "reward_config.yaml").write_text(
        "degradation:\n  weight: 3.0\n"
    )
    # Minimal training_config.yaml
    (config_dir / "training_config.yaml").write_text(
        "total_timesteps: 500000\nseed: 7\n"
    )
    # Minimal paths_config.yaml (can be empty)
    (config_dir / "paths_config.yaml").write_text("")

    return config_dir


@pytest.fixture()
def loader(minimal_config_dir: Path) -> ConfigLoader:
    return ConfigLoader(config_dir=str(minimal_config_dir))


# ===========================================================================
# ConfigLoader Initialisation
# ===========================================================================


class TestConfigLoaderInit:
    def test_valid_dir_creates_loader(self, minimal_config_dir: Path) -> None:
        loader = ConfigLoader(config_dir=str(minimal_config_dir))
        assert loader.config_dir == minimal_config_dir

    def test_missing_dir_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Config directory not found"):
            ConfigLoader(config_dir=str(tmp_path / "nonexistent"))

    def test_missing_yaml_file_raises(self, tmp_path: Path) -> None:
        """If a required YAML file is absent, FileNotFoundError is raised."""
        config_dir = tmp_path / "cfg"
        config_dir.mkdir()
        loader = ConfigLoader(config_dir=str(config_dir))
        with pytest.raises(FileNotFoundError):
            loader.load_env_config()


# ===========================================================================
# Loading Individual Configs
# ===========================================================================


class TestLoadEnvConfig:
    def test_returns_env_config_type(self, loader: ConfigLoader) -> None:
        cfg = loader.load_env_config()
        assert isinstance(cfg, EnvConfig)

    def test_nested_battery_override(self, loader: ConfigLoader) -> None:
        """alpha override in YAML must propagate into BatteryConfig."""
        cfg = loader.load_env_config()
        assert cfg.battery.alpha == pytest.approx(0.004)

    def test_top_level_override(self, loader: ConfigLoader) -> None:
        cfg = loader.load_env_config()
        assert cfg.pv_peak_kw == pytest.approx(30.0)

    def test_missing_fields_use_defaults(self, loader: ConfigLoader) -> None:
        """Fields not in YAML must use the dataclass defaults."""
        cfg = loader.load_env_config()
        assert cfg.battery.beta == pytest.approx(0.73)  # default


class TestLoadRewardConfig:
    def test_returns_reward_config_type(self, loader: ConfigLoader) -> None:
        cfg = loader.load_reward_config()
        assert isinstance(cfg, RewardConfig)

    def test_degradation_weight_override(self, loader: ConfigLoader) -> None:
        cfg = loader.load_reward_config()
        assert cfg.degradation.weight == pytest.approx(3.0)

    def test_other_components_use_defaults(self, loader: ConfigLoader) -> None:
        cfg = loader.load_reward_config()
        assert cfg.cost.weight == pytest.approx(1.0)
        assert cfg.completion.weight == pytest.approx(1.5)


class TestLoadTrainingConfig:
    def test_total_timesteps_override(self, loader: ConfigLoader) -> None:
        cfg = loader.load_training_config()
        assert cfg.total_timesteps == 500_000

    def test_seed_override(self, loader: ConfigLoader) -> None:
        cfg = loader.load_training_config()
        assert cfg.seed == 7


class TestLoadAll:
    def test_returns_xmarl_config(self, loader: ConfigLoader) -> None:
        cfg = loader.load_all()
        assert isinstance(cfg, XMARLConfig)

    def test_sub_configs_correctly_populated(self, loader: ConfigLoader) -> None:
        cfg = loader.load_all()
        assert isinstance(cfg.env, EnvConfig)
        assert isinstance(cfg.agent, AgentConfig)
        assert isinstance(cfg.reward, RewardConfig)
        assert isinstance(cfg.training, TrainingConfig)

    def test_overrides_passed_to_load_all(self, loader: ConfigLoader) -> None:
        overrides = {"training": {"seed": 99}, "env": {"pv_peak_kw": 75.0}}
        cfg = loader.load_all(overrides=overrides)
        assert cfg.training.seed == 99
        assert cfg.env.pv_peak_kw == pytest.approx(75.0)


# ===========================================================================
# Deep Merge
# ===========================================================================


class TestDeepMerge:
    def test_shallow_override(self) -> None:
        base = {"a": 1, "b": 2}
        override = {"b": 99}
        result = ConfigLoader._deep_merge(base, override)
        assert result == {"a": 1, "b": 99}

    def test_nested_merge(self) -> None:
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        override = {"a": {"y": 99}}
        result = ConfigLoader._deep_merge(base, override)
        assert result["a"]["x"] == 1
        assert result["a"]["y"] == 99
        assert result["b"] == 3

    def test_base_not_mutated(self) -> None:
        base = {"a": {"x": 1}}
        original_base = {"a": {"x": 1}}
        ConfigLoader._deep_merge(base, {"a": {"x": 99}})
        assert base == original_base

    def test_list_replaces_not_merges(self) -> None:
        """Lists in override must replace lists in base entirely."""
        base = {"dims": [128, 128]}
        override = {"dims": [256, 256, 256]}
        result = ConfigLoader._deep_merge(base, override)
        assert result["dims"] == [256, 256, 256]


# ===========================================================================
# Schema Validation (__post_init__)
# ===========================================================================


class TestSchemaValidation:
    def test_battery_invalid_alpha_raises(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            BatteryConfig(alpha=-0.1)

    def test_battery_invalid_soc_bounds_raises(self) -> None:
        with pytest.raises(ValueError):
            BatteryConfig(min_soc=0.9, max_soc=0.5)

    def test_ppo_invalid_gamma_raises(self) -> None:
        with pytest.raises(ValueError, match="gamma"):
            PPOConfig(gamma=1.5)

    def test_ppo_invalid_clip_raises(self) -> None:
        with pytest.raises(ValueError, match="clip_epsilon"):
            PPOConfig(clip_epsilon=1.5)

    def test_training_invalid_device_raises(self) -> None:
        with pytest.raises(ValueError, match="device"):
            TrainingConfig(device="tpu")

    def test_training_negative_timesteps_raises(self) -> None:
        with pytest.raises(ValueError):
            TrainingConfig(total_timesteps=-1)

    def test_reward_invalid_dominance_threshold_raises(self) -> None:
        with pytest.raises(ValueError):
            RewardConfig(dominance_warning_threshold=0.0)
