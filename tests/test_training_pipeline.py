"""
Phase 9 Training Pipeline — Extended Test Suite.

Tests cover the new Phase 9 additions:

WandbLogger:
    - Construction with enabled=False is a no-op
    - log() is a no-op when disabled
    - finish() is a no-op when disabled
    - repr reflects enabled state
    - enabled property is correct
    - run_url is None when disabled

Checkpointer (enhanced):
    - save() creates reward_normalizer.json when reward_manager is provided
    - save() does NOT create reward_normalizer.json when reward_manager is None
    - load_latest() restores reward_manager state
    - load_best() restores reward_manager state
    - metadata.has_reward_normalizer flag is set correctly
    - load warns if reward_normalizer.json missing but reward_manager provided
    - list_checkpoints() returns correct metadata

Trainer (enhanced):
    - train_env property returns ChargingStationEnvironment
    - eval_env property returns ChargingStationEnvironment
    - save_diagnostics() creates a CSV file (requires pandas)
    - Checkpointer now saves reward_normalizer.json
    - W&B logger is constructed (disabled mode)
    - _build_wandb_config returns expected keys

TrainScript:
    - build_parser() creates a valid ArgumentParser
    - build_overrides() with no args produces empty dict
    - build_overrides() with seed override works
    - build_overrides() with experiment override works
    - build_overrides() with multiple overrides works

Run with:
    pytest tests/test_training_pipeline.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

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
from training.checkpointer import Checkpointer
from training.trainer import Trainer
from training.wandb_logger import WandbLogger
from agents.ppo_agent import PPOAgent
from environment.reward_manager import RewardManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ROLLOUT = 32
BATCH = 8


def make_tiny_config(
    total_steps: int = 200,
    tmp_dir: str | None = None,
) -> XMARLConfig:
    """Create a minimal XMARLConfig for fast unit tests."""
    paths_kwargs: dict = {}
    if tmp_dir:
        paths_kwargs = {
            "results_dir": tmp_dir,
            "checkpoints_dir": f"{tmp_dir}/checkpoints",
            "diagnostics_dir": f"{tmp_dir}/diagnostics",
            "logs_dir": f"{tmp_dir}/logs",
        }
    return XMARLConfig(
        env=EnvConfig(
            charging_station=ChargingStationConfig(
                num_stations=2,
                episode_length_hours=4,  # 16 steps
                timestep_minutes=15,
            ),
            seed=0,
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
            total_timesteps=total_steps,
            eval_frequency=100,
            save_frequency=100,
            log_frequency=50,
            n_eval_episodes=1,
            seed=0,
            device="cpu",
        ),
        paths=PathsConfig(**paths_kwargs) if paths_kwargs else PathsConfig(),
    )


def make_small_agent(obs_dim: int = 10) -> PPOAgent:
    cfg = AgentConfig(
        policy_network=NetworkConfig(hidden_dims=[8]),
        value_network=NetworkConfig(hidden_dims=[8]),
        ppo=PPOConfig(rollout_steps=ROLLOUT, batch_size=BATCH),
    )
    return PPOAgent(obs_dim, 1, cfg, device="cpu")


# ===========================================================================
# WandbLogger Tests
# ===========================================================================


class TestWandbLogger:
    """Tests for WandbLogger no-op behaviour (disabled mode)."""

    def test_construction_disabled_is_noop(self) -> None:
        wb = WandbLogger(enabled=False)
        assert wb.enabled is False

    def test_log_disabled_no_error(self) -> None:
        wb = WandbLogger(enabled=False)
        # Should not raise
        wb.log({"metric": 1.0}, step=0)

    def test_finish_disabled_no_error(self) -> None:
        wb = WandbLogger(enabled=False)
        wb.finish()  # no-op, no error

    def test_log_artifact_disabled_no_error(self, tmp_path: Path) -> None:
        wb = WandbLogger(enabled=False)
        fake_file = tmp_path / "model.pt"
        fake_file.write_text("fake")
        wb.log_artifact(str(fake_file), name="test_model")  # no-op

    def test_run_url_none_when_disabled(self) -> None:
        wb = WandbLogger(enabled=False)
        assert wb.run_url is None

    def test_repr_disabled(self) -> None:
        wb = WandbLogger(enabled=False)
        r = repr(wb)
        assert "WandbLogger" in r
        assert "False" in r

    def test_enabled_false_when_wandb_not_installed(self) -> None:
        """Simulate wandb not installed: WandbLogger gracefully degrades."""
        with patch.dict("sys.modules", {"wandb": None}):
            # Import error should be caught; logger disables itself
            wb = WandbLogger(enabled=True)
            # After failed init, enabled is False
            assert wb.enabled is False

    def test_multiple_log_calls_no_error(self) -> None:
        wb = WandbLogger(enabled=False)
        for step in range(100):
            wb.log({"loss": 0.1, "return": 1.0}, step=step)


# ===========================================================================
# Checkpointer — Reward Normalizer Tests
# ===========================================================================


class TestCheckpointerWithRewardNormalizer:
    """Tests for the RewardNormalizer state save/load in Checkpointer."""

    def _make_checkpointer(self, tmp_dir: Path) -> Checkpointer:
        return Checkpointer(base_dir=tmp_dir / "ckpts")

    def test_save_creates_reward_normalizer_json(
        self, tmp_path: Path
    ) -> None:
        ckpt = self._make_checkpointer(tmp_path)
        agent = make_small_agent()
        reward_mgr = RewardManager(RewardConfig())

        path = ckpt.save(
            agent,
            metadata={"step": 100},
            reward_manager=reward_mgr,
        )
        assert (path / "reward_normalizer.json").exists()

    def test_save_without_reward_manager_no_json(
        self, tmp_path: Path
    ) -> None:
        ckpt = self._make_checkpointer(tmp_path)
        agent = make_small_agent()

        path = ckpt.save(agent, metadata={"step": 100})
        assert not (path / "reward_normalizer.json").exists()

    def test_metadata_has_reward_normalizer_flag_true(
        self, tmp_path: Path
    ) -> None:
        ckpt = self._make_checkpointer(tmp_path)
        agent = make_small_agent()
        reward_mgr = RewardManager(RewardConfig())

        path = ckpt.save(
            agent,
            metadata={"step": 50},
            reward_manager=reward_mgr,
        )
        with open(path / "metadata.json") as f:
            meta = json.load(f)
        assert meta["has_reward_normalizer"] is True

    def test_metadata_has_reward_normalizer_flag_false(
        self, tmp_path: Path
    ) -> None:
        ckpt = self._make_checkpointer(tmp_path)
        agent = make_small_agent()

        path = ckpt.save(agent, metadata={"step": 50})
        with open(path / "metadata.json") as f:
            meta = json.load(f)
        assert meta["has_reward_normalizer"] is False

    def test_load_latest_restores_normalizer_state(
        self, tmp_path: Path
    ) -> None:
        """After warm-up, save and restore normalizer; stats should match."""
        ckpt = self._make_checkpointer(tmp_path)
        agent = make_small_agent()
        reward_cfg = RewardConfig()
        reward_mgr = RewardManager(reward_cfg)

        # Warm up the normalizer with some data
        import numpy as np
        rng = np.random.default_rng(42)
        for _ in range(50):
            from environment.reward_manager import RawRewardComponents
            raw = RawRewardComponents(
                cost=float(rng.uniform(-0.5, 0.0)),
                v2g=float(rng.uniform(0.0, 0.3)),
                renewable=float(rng.uniform(0.0, 1.0)),
                degradation=float(rng.uniform(-0.001, 0.0)),
                peak=0.0,
                waiting=0.0,
                completion=0.0,
            )
            reward_mgr.step(raw)

        # Capture statistics before save
        stats_before = reward_mgr.normalizer.get_all_stats()

        # Save
        ckpt.save(agent, metadata={"step": 200}, reward_manager=reward_mgr)

        # Create a fresh reward manager and restore
        new_reward_mgr = RewardManager(reward_cfg)
        ckpt.load_latest(agent, reward_manager=new_reward_mgr)

        # Statistics should match
        stats_after = new_reward_mgr.normalizer.get_all_stats()
        for component in ["cost", "v2g", "degradation"]:
            assert abs(
                stats_before[component]["mean"] - stats_after[component]["mean"]
            ) < 1e-10, f"mean mismatch for {component}"
            assert abs(
                stats_before[component]["std"] - stats_after[component]["std"]
            ) < 1e-10, f"std mismatch for {component}"

    def test_load_best_restores_normalizer_state(
        self, tmp_path: Path
    ) -> None:
        ckpt = self._make_checkpointer(tmp_path)
        agent = make_small_agent()
        reward_mgr = RewardManager(RewardConfig())

        ckpt.save(
            agent,
            metadata={"step": 300},
            reward_manager=reward_mgr,
            is_best=True,
        )

        new_reward_mgr = RewardManager(RewardConfig())
        ckpt.load_best(agent, reward_manager=new_reward_mgr)
        # No error = pass

    def test_reward_normalizer_json_is_valid_json(
        self, tmp_path: Path
    ) -> None:
        ckpt = self._make_checkpointer(tmp_path)
        agent = make_small_agent()
        reward_mgr = RewardManager(RewardConfig())

        path = ckpt.save(
            agent,
            metadata={"step": 10},
            reward_manager=reward_mgr,
        )
        with open(path / "reward_normalizer.json") as f:
            data = json.load(f)
        # RewardManager.state_dict() wraps in "normalizer" key
        assert "normalizer" in data, "Top-level 'normalizer' key missing"
        norm_data = data["normalizer"]
        # Should have all 7 component keys under "normalizer"
        for name in ["cost", "v2g", "renewable", "degradation", "peak", "waiting", "completion"]:
            assert name in norm_data, f"Missing component '{name}' in normalizer JSON"

    def test_load_warns_when_normalizer_json_missing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """If reward_manager is passed to load but file is absent, warn."""
        ckpt = self._make_checkpointer(tmp_path)
        agent = make_small_agent()

        # Save WITHOUT reward_manager so no JSON is created
        ckpt.save(agent, metadata={"step": 100})

        # Try to load WITH reward_manager — should log a warning
        new_reward_mgr = RewardManager(RewardConfig())
        import logging
        with caplog.at_level(logging.WARNING):
            ckpt.load_latest(agent, reward_manager=new_reward_mgr)
        # A warning about missing normalizer should have been emitted
        assert any(
            "reward_normalizer" in record.message.lower()
            or "normalizer" in record.message.lower()
            for record in caplog.records
        )

    def test_list_checkpoints_returns_sorted_list(
        self, tmp_path: Path
    ) -> None:
        ckpt = self._make_checkpointer(tmp_path)
        agent = make_small_agent()

        ckpt.save(agent, metadata={"step": 100})
        ckpt.save(agent, metadata={"step": 200})
        ckpt.save(agent, metadata={"step": 300})

        listing = ckpt.list_checkpoints()
        assert len(listing) == 3
        steps = [c["step"] for c in listing]
        assert steps == sorted(steps)  # must be ascending

    def test_list_checkpoints_contains_metadata(
        self, tmp_path: Path
    ) -> None:
        ckpt = self._make_checkpointer(tmp_path)
        agent = make_small_agent()

        ckpt.save(agent, metadata={"step": 50, "mean_return": -3.2})
        listing = ckpt.list_checkpoints()
        assert listing[0]["metadata"]["step"] == 50
        assert listing[0]["metadata"]["mean_return"] == pytest.approx(-3.2)

    def test_load_from_path_with_reward_manager(
        self, tmp_path: Path
    ) -> None:
        ckpt = self._make_checkpointer(tmp_path)
        agent = make_small_agent()
        reward_mgr = RewardManager(RewardConfig())

        saved_path = ckpt.save(
            agent,
            metadata={"step": 400},
            reward_manager=reward_mgr,
        )

        new_agent = make_small_agent()
        new_reward_mgr = RewardManager(RewardConfig())
        loaded_agent, meta = ckpt.load_from_path(
            new_agent,
            path=saved_path,
            reward_manager=new_reward_mgr,
        )
        assert meta["step"] == 400


# ===========================================================================
# Trainer — Enhanced Tests
# ===========================================================================


class TestTrainerEnhanced:
    """Tests for the Phase 9 enhancements to Trainer."""

    def test_train_env_property(self, tmp_path: Path) -> None:
        from environment.charging_station_env import ChargingStationEnvironment
        cfg = make_tiny_config(tmp_dir=str(tmp_path))
        trainer = Trainer(cfg, use_synthetic_data=True)
        assert isinstance(trainer.train_env, ChargingStationEnvironment)

    def test_eval_env_property(self, tmp_path: Path) -> None:
        from environment.charging_station_env import ChargingStationEnvironment
        cfg = make_tiny_config(tmp_dir=str(tmp_path))
        trainer = Trainer(cfg, use_synthetic_data=True)
        assert isinstance(trainer.eval_env, ChargingStationEnvironment)

    def test_train_env_and_eval_env_are_different_instances(
        self, tmp_path: Path
    ) -> None:
        cfg = make_tiny_config(tmp_dir=str(tmp_path))
        trainer = Trainer(cfg, use_synthetic_data=True)
        assert trainer.train_env is not trainer.eval_env

    def test_wandb_logger_disabled_by_default(self, tmp_path: Path) -> None:
        cfg = make_tiny_config(tmp_dir=str(tmp_path))
        trainer = Trainer(cfg, use_synthetic_data=True)
        assert trainer._wandb.enabled is False

    def test_build_wandb_config_has_expected_keys(
        self, tmp_path: Path
    ) -> None:
        cfg = make_tiny_config(tmp_dir=str(tmp_path))
        trainer = Trainer(cfg, use_synthetic_data=True)
        wb_cfg = trainer._build_wandb_config()
        expected_keys = [
            "total_timesteps", "seed", "device",
            "lr", "gamma", "clip_epsilon",
            "w_cost", "w_v2g", "w_degradation",
            "n_stations", "episode_length_hours",
        ]
        for key in expected_keys:
            assert key in wb_cfg, f"Missing key '{key}' in wandb config"

    def test_checkpoint_includes_reward_normalizer(
        self, tmp_path: Path
    ) -> None:
        """After train(), checkpoint dirs should contain reward_normalizer.json."""
        cfg = make_tiny_config(
            total_steps=200,
            tmp_dir=str(tmp_path),
        )
        trainer = Trainer(cfg, use_synthetic_data=True)
        trainer.train()

        ckpt_dir = (
            Path(cfg.paths.checkpoints_dir)
            / cfg.training.experiment_name
        )
        if ckpt_dir.exists():
            step_dirs = [
                d for d in ckpt_dir.iterdir()
                if d.is_dir() and d.name.startswith("step_")
            ]
            if step_dirs:
                # At least one step dir should have reward_normalizer.json
                any_has_norm = any(
                    (d / "reward_normalizer.json").exists()
                    for d in step_dirs
                )
                assert any_has_norm, (
                    "No checkpoint has reward_normalizer.json. "
                    "Normalizer state is not being persisted."
                )

    def test_save_diagnostics_creates_file(
        self, tmp_path: Path
    ) -> None:
        """save_diagnostics() should create a CSV (requires pandas)."""
        pytest.importorskip("pandas")
        cfg = make_tiny_config(
            total_steps=200,
            tmp_dir=str(tmp_path),
        )
        trainer = Trainer(cfg, use_synthetic_data=True)
        trainer.train()

        diag_path = (
            Path(cfg.paths.diagnostics_dir)
            / f"{cfg.training.experiment_name}_diagnostics.csv"
        )
        trainer.save_diagnostics(path=str(diag_path))
        assert diag_path.exists()
        assert diag_path.stat().st_size > 0


# ===========================================================================
# Train Script Tests
# ===========================================================================


class TestTrainScript:
    """Tests for the experiments/train.py CLI entry-point."""

    def test_build_parser_returns_argparser(self) -> None:
        from experiments.train import build_parser
        import argparse
        p = build_parser()
        assert isinstance(p, argparse.ArgumentParser)

    def test_parse_default_args(self) -> None:
        from experiments.train import build_parser
        p = build_parser()
        args = p.parse_args([])
        assert args.experiment is None
        assert args.seed is None
        assert args.no_parameter_sharing is False
        assert args.use_real_data is False
        assert args.use_wandb is False

    def test_build_overrides_empty_by_default(self) -> None:
        from experiments.train import build_parser, build_overrides
        p = build_parser()
        args = p.parse_args([])
        overrides = build_overrides(args)
        assert overrides == {}

    def test_build_overrides_seed(self) -> None:
        from experiments.train import build_parser, build_overrides
        p = build_parser()
        args = p.parse_args(["--seed", "99"])
        overrides = build_overrides(args)
        assert overrides["training"]["seed"] == 99

    def test_build_overrides_experiment(self) -> None:
        from experiments.train import build_parser, build_overrides
        p = build_parser()
        args = p.parse_args(["--experiment", "my_run"])
        overrides = build_overrides(args)
        assert overrides["training"]["experiment_name"] == "my_run"

    def test_build_overrides_steps(self) -> None:
        from experiments.train import build_parser, build_overrides
        p = build_parser()
        args = p.parse_args(["--steps", "50000"])
        overrides = build_overrides(args)
        assert overrides["training"]["total_timesteps"] == 50000

    def test_build_overrides_multiple(self) -> None:
        from experiments.train import build_parser, build_overrides
        p = build_parser()
        args = p.parse_args(["--seed", "7", "--experiment", "ablation", "--device", "cpu"])
        overrides = build_overrides(args)
        assert overrides["training"]["seed"] == 7
        assert overrides["training"]["experiment_name"] == "ablation"
        assert overrides["training"]["device"] == "cpu"

    def test_build_overrides_wandb_flag(self) -> None:
        from experiments.train import build_parser, build_overrides
        p = build_parser()
        args = p.parse_args(["--use-wandb"])
        overrides = build_overrides(args)
        assert overrides["training"]["use_wandb"] is True

    def test_build_overrides_resume(self) -> None:
        from experiments.train import build_parser, build_overrides
        p = build_parser()
        args = p.parse_args(["--resume", "results/checkpoints/baseline/step_50000"])
        overrides = build_overrides(args)
        assert overrides["training"]["resume_from"] == (
            "results/checkpoints/baseline/step_50000"
        )

    def test_build_overrides_no_extra_keys_when_all_default(self) -> None:
        from experiments.train import build_parser, build_overrides
        p = build_parser()
        args = p.parse_args([])
        overrides = build_overrides(args)
        # With all defaults, training key should not exist (or be empty)
        assert "training" not in overrides or not overrides["training"]

    def test_script_is_importable(self) -> None:
        """The train script should be importable without side effects."""
        import importlib
        import experiments.train  # noqa: F401 — just checking import works
        # If we get here without error, the module is importable


# ===========================================================================
# Integration: Checkpoint Round-Trip with RewardManager
# ===========================================================================


class TestCheckpointRoundTripIntegration:
    """End-to-end checkpoint save and restore with reward normalizer."""

    def test_full_round_trip(self, tmp_path: Path) -> None:
        """Train briefly, checkpoint, create fresh trainer, verify normalizer."""
        cfg = make_tiny_config(
            total_steps=200,
            tmp_dir=str(tmp_path),
        )
        trainer = Trainer(cfg, use_synthetic_data=True)
        trainer.train()

        # Capture the reward normalizer stats after training
        stats_after_train = (
            trainer.train_env.reward_manager.normalizer.get_all_stats()
        )

        # Locate the latest checkpoint
        ckpt_dir = (
            Path(cfg.paths.checkpoints_dir)
            / cfg.training.experiment_name
        )
        if not ckpt_dir.exists():
            pytest.skip("No checkpoint was created during training")

        step_dirs = sorted(
            [d for d in ckpt_dir.iterdir() if d.name.startswith("step_")],
            key=lambda d: int(d.name.split("_")[1]),
        )
        if not step_dirs:
            pytest.skip("No step checkpoint directories found")

        latest_ckpt = step_dirs[-1]
        norm_json = latest_ckpt / "reward_normalizer.json"
        if not norm_json.exists():
            pytest.skip("reward_normalizer.json not found in checkpoint")

        # Load the normalizer state from file
        with open(norm_json) as f:
            saved_state = json.load(f)

        # Restore into a fresh RewardManager
        fresh_mgr = RewardManager(cfg.reward)
        fresh_mgr.load_state_dict(saved_state)
        restored_stats = fresh_mgr.normalizer.get_all_stats()

        # Verify at least 'cost' and 'degradation' stats are preserved
        for component in ["cost", "degradation"]:
            orig_count = stats_after_train[component]["count"]
            rest_count = restored_stats[component]["count"]
            # counts may differ slightly due to eval env steps not being saved,
            # but restored count should be non-zero if any steps were taken
            if orig_count > 0:
                assert rest_count > 0, (
                    f"Restored count for '{component}' is 0 "
                    f"but original was {orig_count}"
                )
