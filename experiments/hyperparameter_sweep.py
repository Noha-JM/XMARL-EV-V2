"""
XMARL-EV V2 — Hyperparameter Sweep (Phase 12).

Purpose:
    Run a grid search over key PPO and reward hyperparameters.
    Each configuration is trained for a short budget and evaluated.
    Results are ranked by mean evaluation return.

    Supports:
        - Grid search (all combinations)
        - Random search (sample N random configs)

Usage:
    python experiments/hyperparameter_sweep.py --mode grid --steps 50000
    python experiments/hyperparameter_sweep.py --mode random --n-trials 20
    python experiments/hyperparameter_sweep.py --output-dir results/hparam_sweep
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import ConfigLoader
from evaluation.evaluator import Evaluator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hyperparameter search space
# ---------------------------------------------------------------------------

GRID_SPACE: dict[str, list[Any]] = {
    "learning_rate": [1e-4, 3e-4, 1e-3],
    "gamma": [0.95, 0.99],
    "entropy_coef": [0.005, 0.01, 0.02],
    "degradation_weight": [1.0, 2.0, 3.0],
}

RANDOM_SPACE: dict[str, Any] = {
    "learning_rate": ("log_uniform", 1e-5, 1e-2),
    "gamma": ("uniform", 0.90, 0.999),
    "entropy_coef": ("log_uniform", 0.001, 0.05),
    "degradation_weight": ("uniform", 0.5, 4.0),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="XMARL-EV V2: Hyperparameter Sweep",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", type=str, default="grid",
                   choices=["grid", "random"],
                   help="Search mode: 'grid' (all combos) or 'random' (sample).")
    p.add_argument("--n-trials", type=int, default=10, dest="n_trials",
                   help="Number of random trials (used when mode=random).")
    p.add_argument("--steps", type=int, default=50_000,
                   help="Training steps per configuration.")
    p.add_argument("--n-eval-episodes", type=int, default=5, dest="n_eval_episodes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="results/hparam_sweep",
                   dest="output_dir")
    p.add_argument("--config-dir", type=str, default="config", dest="config_dir")
    p.add_argument("--log-level", type=str, default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def _sample_random_config(rng: random.Random) -> dict[str, Any]:
    """Sample one random configuration from RANDOM_SPACE.

    Args:
        rng: Python random.Random instance.

    Returns:
        Dict mapping hyperparameter name → sampled value.
    """
    config: dict[str, Any] = {}
    for name, spec in RANDOM_SPACE.items():
        kind = spec[0]
        if kind == "uniform":
            config[name] = rng.uniform(spec[1], spec[2])
        elif kind == "log_uniform":
            import math
            log_val = rng.uniform(math.log(spec[1]), math.log(spec[2]))
            config[name] = math.exp(log_val)
    return config


def _grid_configs() -> list[dict[str, Any]]:
    """Generate all grid search configurations."""
    keys = list(GRID_SPACE.keys())
    values = list(GRID_SPACE.values())
    configs = []
    for combo in itertools.product(*values):
        configs.append(dict(zip(keys, combo)))
    return configs


def _build_overrides(hp: dict[str, Any], steps: int,
                     trial_name: str, output_dir: Path) -> dict[str, Any]:
    """Convert HP dict to ConfigLoader overrides dict.

    Args:
        hp: Hyperparameter dict.
        steps: Training steps.
        trial_name: Unique name for this trial.
        output_dir: Base output directory.

    Returns:
        Nested overrides dict.
    """
    overrides: dict[str, Any] = {
        "training": {
            "total_timesteps": steps,
            "experiment_name": trial_name,
            "eval_frequency": max(steps // 5, 1000),
            "save_frequency": max(steps // 2, 5000),
            "log_frequency": max(steps // 10, 200),
        },
        "agent": {
            "ppo": {},
        },
        "reward": {},
        "paths": {
            "checkpoints_dir": str(output_dir / "checkpoints"),
            "results_dir": str(output_dir),
            "logs_dir": str(output_dir / "logs"),
            "diagnostics_dir": str(output_dir / "diagnostics"),
        },
    }

    ppo_map = {
        "learning_rate": "learning_rate",
        "gamma": "gamma",
        "entropy_coef": "entropy_coef",
    }
    for hp_name, cfg_name in ppo_map.items():
        if hp_name in hp:
            overrides["agent"]["ppo"][cfg_name] = hp[hp_name]

    if "degradation_weight" in hp:
        overrides["reward"]["degradation"] = {"weight": hp["degradation_weight"]}

    return overrides


def _run_trial(
    config_dir: str,
    hp: dict[str, Any],
    steps: int,
    n_eval: int,
    seed: int,
    trial_name: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Train and evaluate one hyperparameter configuration.

    Args:
        config_dir: Config directory path.
        hp: Hyperparameter dict for this trial.
        steps: Training steps.
        n_eval: Evaluation episodes.
        seed: Random seed.
        trial_name: Unique trial identifier.
        output_dir: Output directory for this trial.

    Returns:
        Result dict with hyperparameters and evaluation metrics.
    """
    from training.trainer import Trainer

    overrides = _build_overrides(hp, steps, trial_name, output_dir)
    overrides["training"]["seed"] = seed

    config = ConfigLoader(config_dir).load_all(overrides=overrides)

    # Train
    trainer = Trainer(config, use_synthetic_data=True)
    trainer.train()

    # Find best checkpoint
    ckpt_dir = (
        Path(config.paths.checkpoints_dir)
        / config.training.experiment_name
        / "best"
    )
    ckpt_path = str(ckpt_dir) if ckpt_dir.exists() else None

    # Evaluate
    evaluator = Evaluator(config, checkpoint_path=ckpt_path,
                          use_synthetic_data=True)
    result = evaluator.evaluate(n_episodes=n_eval, seed=seed)

    return {
        "trial_name": trial_name,
        "hyperparameters": hp,
        "mean_return": result.mean_return,
        "std_return": result.std_return,
        "mean_soh": result.mean_soh,
        "ev_satisfaction": result.mean_ev_satisfaction_rate,
    }


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build list of configs to evaluate
    if args.mode == "grid":
        hp_configs = _grid_configs()
        logger.info("Grid search: %d configurations", len(hp_configs))
    else:
        rng = random.Random(args.seed)
        hp_configs = [_sample_random_config(rng) for _ in range(args.n_trials)]
        logger.info("Random search: %d trials", len(hp_configs))

    results = []
    for i, hp in enumerate(hp_configs):
        trial_name = f"trial_{i:03d}"
        logger.info("[%d/%d] %s: %s", i + 1, len(hp_configs), trial_name, hp)
        trial_out = out_dir / trial_name
        trial_out.mkdir(parents=True, exist_ok=True)
        try:
            row = _run_trial(
                args.config_dir, hp, args.steps, args.n_eval_episodes,
                args.seed + i, trial_name, trial_out,
            )
            results.append(row)
            logger.info("  → return=%.4f, soh=%.4f", row["mean_return"], row["mean_soh"])
        except Exception as exc:
            logger.error("  Trial %s failed: %s", trial_name, exc)

    if not results:
        logger.error("All trials failed.")
        return 1

    # Rank by mean_return
    results.sort(key=lambda r: r["mean_return"], reverse=True)

    logger.info("=" * 70)
    logger.info("Hyperparameter Sweep Results (top 5)")
    logger.info("-" * 70)
    for rank, row in enumerate(results[:5], start=1):
        logger.info(
            "[%d] %s  return=%.4f  hp=%s",
            rank, row["trial_name"], row["mean_return"], row["hyperparameters"],
        )
    logger.info("=" * 70)

    out_path = out_dir / "sweep_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Sweep results saved to %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
