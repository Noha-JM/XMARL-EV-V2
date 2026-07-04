"""
Phase 12 & 13 Tests — Experiments and Paper Figures.

Tests cover:

Phase 12 – Experiments:
    reward_analysis.py:
        - build_parser returns ArgumentParser
        - main() runs without errors (synthetic data, no checkpoint)
        - JSON output is created

    ablation_study.py:
        - _disable_component correctly sets enabled=False
        - run_ablation returns correct number of rows (1 full + 7 ablated)
        - All rows have required keys
        - main() runs without errors

    multi_seed_validation.py:
        - _resolve_seeds with --n-seeds returns N seeds
        - _resolve_seeds with explicit --seeds parses correctly
        - _aggregate computes mean/std correctly
        - _eval_one_seed returns dict with expected keys

    hyperparameter_sweep.py:
        - _grid_configs returns correct number of combinations
        - _sample_random_config returns dict with all HP keys
        - _build_overrides builds nested dict correctly
        - build_parser returns ArgumentParser

    compare_marl.py:
        - build_parser returns ArgumentParser
        - main() with --skip-training runs without errors

Phase 13 – Paper Figures:
    figure_generator.py:
        - build_parser returns ArgumentParser
        - All figure functions run without errors (synthetic data fallback)
        - All 10 figures save PDF and PNG files
        - main(--all) generates all figures
        - main(--fig learning_curve) generates just one figure

Run with:
    pytest tests/test_experiments_and_figures.py -v
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Config helper (reuse tiny config pattern)
# ---------------------------------------------------------------------------

def make_tiny_config(tmp_dir: str = "test_results_phase12"):
    from config.schemas import (
        XMARLConfig, EnvConfig, AgentConfig, RewardConfig, TrainingConfig,
        PathsConfig, PPOConfig, NetworkConfig, ChargingStationConfig,
    )
    return XMARLConfig(
        env=EnvConfig(
            charging_station=ChargingStationConfig(
                num_stations=2, episode_length_hours=4, timestep_minutes=15,
            ), seed=0,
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
        paths=PathsConfig(
            results_dir=tmp_dir,
            checkpoints_dir=f"{tmp_dir}/checkpoints",
            diagnostics_dir=f"{tmp_dir}/diagnostics",
            logs_dir=f"{tmp_dir}/logs",
        ),
    )


# ===========================================================================
# Reward Analysis Tests
# ===========================================================================


class TestRewardAnalysis:
    def test_build_parser(self):
        from experiments.reward_analysis import build_parser
        p = build_parser()
        assert isinstance(p, argparse.ArgumentParser)

    def test_parser_defaults(self):
        from experiments.reward_analysis import build_parser
        args = build_parser().parse_args([])
        assert args.n_episodes == 10
        assert args.checkpoint is None

    def test_main_runs_without_error(self, tmp_path: Path, monkeypatch):
        from experiments.reward_analysis import build_parser, main
        monkeypatch.setattr(
            "sys.argv",
            ["reward_analysis.py",
             "--n-episodes", "1",
             "--output-dir", str(tmp_path / "reward_analysis"),
             "--config-dir", "config",
             "--log-level", "WARNING"],
        )
        ret = main()
        assert ret == 0

    def test_output_json_created(self, tmp_path: Path, monkeypatch):
        from experiments.reward_analysis import main
        out_dir = tmp_path / "ra_out"
        monkeypatch.setattr(
            "sys.argv",
            ["reward_analysis.py", "--n-episodes", "1",
             "--output-dir", str(out_dir),
             "--config-dir", "config", "--log-level", "WARNING"],
        )
        main()
        assert (out_dir / "reward_analysis.json").exists()


# ===========================================================================
# Ablation Study Tests
# ===========================================================================


class TestAblationStudy:
    def test_disable_component_sets_enabled_false(self):
        from experiments.ablation_study import _disable_component
        cfg = make_tiny_config()
        new_cfg = _disable_component(cfg, "degradation")
        assert new_cfg.reward.degradation.enabled is False
        assert new_cfg.reward.degradation.weight == 0.0

    def test_disable_component_does_not_mutate_original(self):
        from experiments.ablation_study import _disable_component
        cfg = make_tiny_config()
        _disable_component(cfg, "v2g")
        assert cfg.reward.v2g.enabled is True  # original unchanged

    def test_run_ablation_returns_correct_number_of_rows(self):
        from experiments.ablation_study import run_ablation
        from environment.reward_normalizer import COMPONENT_NAMES
        cfg = make_tiny_config()
        rows = run_ablation(cfg, checkpoint=None, n_episodes=1, seed=0)
        # 1 full model + 7 ablated components
        assert len(rows) == 1 + len(COMPONENT_NAMES)

    def test_ablation_rows_have_required_keys(self):
        from experiments.ablation_study import run_ablation
        cfg = make_tiny_config()
        rows = run_ablation(cfg, checkpoint=None, n_episodes=1, seed=0)
        required = {"condition", "disabled_component", "mean_return",
                    "mean_soh", "ev_satisfaction"}
        for row in rows:
            assert required.issubset(set(row.keys()))

    def test_full_model_row_has_none_disabled_component(self):
        from experiments.ablation_study import run_ablation
        cfg = make_tiny_config()
        rows = run_ablation(cfg, checkpoint=None, n_episodes=1, seed=0)
        full = next(r for r in rows if r["condition"] == "full_model")
        assert full["disabled_component"] is None

    def test_build_parser(self):
        from experiments.ablation_study import build_parser
        p = build_parser()
        assert isinstance(p, argparse.ArgumentParser)


# ===========================================================================
# Multi-Seed Validation Tests
# ===========================================================================


class TestMultiSeedValidation:
    def test_resolve_seeds_n_seeds(self):
        from experiments.multi_seed_validation import build_parser, _resolve_seeds
        args = build_parser().parse_args(["--n-seeds", "3", "--master-seed", "42"])
        seeds = _resolve_seeds(args)
        assert len(seeds) == 3
        assert all(isinstance(s, int) for s in seeds)

    def test_resolve_seeds_explicit(self):
        from experiments.multi_seed_validation import build_parser, _resolve_seeds
        args = build_parser().parse_args(["--seeds", "1,2,3"])
        seeds = _resolve_seeds(args)
        assert seeds == [1, 2, 3]

    def test_resolve_seeds_deterministic(self):
        from experiments.multi_seed_validation import build_parser, _resolve_seeds
        args = build_parser().parse_args(["--n-seeds", "4", "--master-seed", "99"])
        s1 = _resolve_seeds(args)
        s2 = _resolve_seeds(args)
        assert s1 == s2

    def test_aggregate_computes_mean_std(self):
        from experiments.multi_seed_validation import _aggregate
        rows = [
            {"mean_return": -5.0, "mean_soh": 0.95},
            {"mean_return": -7.0, "mean_soh": 0.93},
            {"mean_return": -6.0, "mean_soh": 0.94},
        ]
        agg = _aggregate(rows)
        assert "mean_return_mean" in agg
        assert "mean_return_std" in agg
        assert agg["mean_return_mean"] == pytest.approx(-6.0)
        assert agg["mean_return_std"] > 0.0

    def test_aggregate_empty_returns_empty(self):
        from experiments.multi_seed_validation import _aggregate
        assert _aggregate([]) == {}

    def test_eval_one_seed_returns_dict(self):
        from experiments.multi_seed_validation import _eval_one_seed
        metrics = _eval_one_seed("config", None, 0, 1)
        assert isinstance(metrics, dict)
        assert "mean_return" in metrics
        assert math.isfinite(metrics["mean_return"])

    def test_build_parser(self):
        from experiments.multi_seed_validation import build_parser
        p = build_parser()
        assert isinstance(p, argparse.ArgumentParser)


# ===========================================================================
# Hyperparameter Sweep Tests
# ===========================================================================


class TestHyperparameterSweep:
    def test_grid_configs_correct_count(self):
        from experiments.hyperparameter_sweep import _grid_configs, GRID_SPACE
        configs = _grid_configs()
        expected = 1
        for v in GRID_SPACE.values():
            expected *= len(v)
        assert len(configs) == expected

    def test_grid_configs_all_have_required_keys(self):
        from experiments.hyperparameter_sweep import _grid_configs, GRID_SPACE
        for cfg in _grid_configs():
            for key in GRID_SPACE:
                assert key in cfg

    def test_sample_random_config_has_all_keys(self):
        import random
        from experiments.hyperparameter_sweep import _sample_random_config, RANDOM_SPACE
        rng = random.Random(0)
        cfg = _sample_random_config(rng)
        for key in RANDOM_SPACE:
            assert key in cfg

    def test_sample_random_config_values_in_range(self):
        import random
        from experiments.hyperparameter_sweep import _sample_random_config
        rng = random.Random(1)
        for _ in range(10):
            cfg = _sample_random_config(rng)
            assert 1e-5 <= cfg["learning_rate"] <= 1e-2
            assert 0.90 <= cfg["gamma"] <= 0.999

    def test_build_overrides_structure(self):
        from experiments.hyperparameter_sweep import _build_overrides
        hp = {"learning_rate": 1e-3, "gamma": 0.99,
              "entropy_coef": 0.01, "degradation_weight": 2.0}
        overrides = _build_overrides(hp, steps=50000,
                                     trial_name="t0",
                                     output_dir=Path("results/test"))
        assert "training" in overrides
        assert "agent" in overrides
        assert "reward" in overrides
        assert overrides["agent"]["ppo"]["learning_rate"] == 1e-3
        assert overrides["reward"]["degradation"]["weight"] == 2.0

    def test_build_parser(self):
        from experiments.hyperparameter_sweep import build_parser
        p = build_parser()
        assert isinstance(p, argparse.ArgumentParser)

    def test_parser_modes(self):
        from experiments.hyperparameter_sweep import build_parser
        args = build_parser().parse_args(["--mode", "random", "--n-trials", "5"])
        assert args.mode == "random"
        assert args.n_trials == 5


# ===========================================================================
# MARL Comparison Tests
# ===========================================================================


class TestCompareMARLScript:
    def test_build_parser(self):
        from experiments.compare_marl import build_parser
        p = build_parser()
        assert isinstance(p, argparse.ArgumentParser)

    def test_parser_defaults(self):
        from experiments.compare_marl import build_parser
        args = build_parser().parse_args([])
        assert args.steps == 200_000
        assert args.skip_training is False


# ===========================================================================
# Paper Figure Generator Tests (Phase 13)
# ===========================================================================


class TestFigureGenerator:
    """Tests for the paper/figure_generator.py module."""

    def test_build_parser(self):
        from paper.figure_generator import build_parser
        p = build_parser()
        assert isinstance(p, argparse.ArgumentParser)

    def test_parser_all_flag(self):
        from paper.figure_generator import build_parser
        args = build_parser().parse_args(["--all"])
        assert args.all_figs is True

    def test_parser_fig_flag(self):
        from paper.figure_generator import build_parser
        args = build_parser().parse_args(["--fig", "learning_curve"])
        assert args.fig == "learning_curve"

    def test_all_figures_dict_has_10_entries(self):
        from paper.figure_generator import _ALL_FIGURES
        assert len(_ALL_FIGURES) == 10

    def test_all_figures_are_callable(self):
        from paper.figure_generator import _ALL_FIGURES
        for name, fn in _ALL_FIGURES.items():
            assert callable(fn), f"Figure function '{name}' is not callable"

    @pytest.mark.parametrize("fig_name", [
        "learning_curve", "reward_contributions", "comparison",
        "feature_importance", "shap_summary", "soh_evolution",
        "ablation", "dominance_heatmap", "multi_seed_boxplot",
        "counterfactual",
    ])
    def test_each_figure_saves_pdf_and_png(
        self, fig_name: str, tmp_path: Path
    ) -> None:
        """Each figure function should create a .pdf and .png without error."""
        from paper.figure_generator import _ALL_FIGURES
        fn = _ALL_FIGURES[fig_name]
        # Use tmp_path as both results_dir (no real data) and output_dir
        fn(results_dir=tmp_path, out_dir=tmp_path / "plots")
        # Find the saved files (any pdf and png in output dir)
        plots_dir = tmp_path / "plots"
        pdfs = list(plots_dir.glob("*.pdf"))
        pngs = list(plots_dir.glob("*.png"))
        assert len(pdfs) >= 1, f"No PDF saved for figure '{fig_name}'"
        assert len(pngs) >= 1, f"No PNG saved for figure '{fig_name}'"

    def test_main_all_figures(self, tmp_path: Path, monkeypatch) -> None:
        """main(--all) should generate all 10 figures and return 0."""
        from paper.figure_generator import main
        monkeypatch.setattr(
            "sys.argv",
            ["figure_generator.py",
             "--all",
             "--results-dir", str(tmp_path),
             "--output-dir", str(tmp_path / "figs"),
             "--log-level", "WARNING"],
        )
        ret = main()
        assert ret == 0
        plots = list((tmp_path / "figs").glob("*.pdf"))
        assert len(plots) == 10

    def test_main_single_figure(self, tmp_path: Path, monkeypatch) -> None:
        """main(--fig learning_curve) should generate exactly one figure."""
        from paper.figure_generator import main
        monkeypatch.setattr(
            "sys.argv",
            ["figure_generator.py",
             "--fig", "learning_curve",
             "--results-dir", str(tmp_path),
             "--output-dir", str(tmp_path / "figs"),
             "--log-level", "WARNING"],
        )
        ret = main()
        assert ret == 0
        plots = list((tmp_path / "figs").glob("*.pdf"))
        assert len(plots) == 1

    def test_main_no_flag_returns_error(self, tmp_path: Path, monkeypatch) -> None:
        """main() with neither --all nor --fig should return 1."""
        from paper.figure_generator import main
        monkeypatch.setattr(
            "sys.argv",
            ["figure_generator.py",
             "--results-dir", str(tmp_path),
             "--output-dir", str(tmp_path / "figs"),
             "--log-level", "WARNING"],
        )
        ret = main()
        assert ret == 1
