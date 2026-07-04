"""
XMARL-EV V2 — Multi-Seed Statistical Validation (Phase 12).

Purpose:
    Train N independent runs from different seeds and report mean ± std
    across all metrics.  This is required for publication-quality results —
    single-seed results are not statistically meaningful.

    Each seed produces one training run and one evaluation.  Results are
    aggregated and reported with mean, std, min, max across seeds.

Usage:
    python experiments/multi_seed_validation.py --n-seeds 5 --steps 100000
    python experiments/multi_seed_validation.py --seeds 42,7,13,99,2024
    python experiments/multi_seed_validation.py --eval-only --checkpoints-dir results/checkpoints
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import ConfigLoader
from utils.seed_manager import SeedManager
from training.trainer import Trainer
from evaluation.evaluator import Evaluator

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="XMARL-EV V2: Multi-Seed Statistical Validation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--n-seeds", type=int, default=5, dest="n_seeds",
                   help="Number of independent seeds to run.")
    p.add_argument("--master-seed", type=int, default=42, dest="master_seed",
                   help="Master seed used to generate the N child seeds.")
    p.add_argument("--seeds", type=str, default=None,
                   help="Explicit comma-separated seed list (overrides --n-seeds).")
    p.add_argument("--steps", type=int, default=200_000,
                   help="Training steps per seed.")
    p.add_argument("--n-eval-episodes", type=int, default=10, dest="n_eval_episodes")
    p.add_argument("--eval-only", action="store_true", default=False, dest="eval_only",
                   help="Skip training; only evaluate existing checkpoints.")
    p.add_argument("--checkpoints-dir", type=str, default="results/checkpoints",
                   dest="checkpoints_dir",
                   help="Root checkpoint directory (used with --eval-only).")
    p.add_argument("--output-dir", type=str, default="results/multi_seed",
                   dest="output_dir")
    p.add_argument("--config-dir", type=str, default="config", dest="config_dir")
    p.add_argument("--log-level", type=str, default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def _resolve_seeds(args: argparse.Namespace) -> list[int]:
    """Parse seed list from CLI args."""
    if args.seeds is not None:
        return [int(s.strip()) for s in args.seeds.split(",")]
    return SeedManager.generate_seeds(args.master_seed, args.n_seeds)


def _train_one_seed(
    config_dir: str,
    seed: int,
    steps: int,
    output_dir: Path,
) -> str:
    """Train one PPO run and return the checkpoint path.

    Args:
        config_dir: Path to config directory.
        seed: Random seed for this run.
        steps: Total training steps.
        output_dir: Base directory for checkpoints.

    Returns:
        Path to the best checkpoint directory.
    """
    from utils.config_loader import ConfigLoader

    overrides = {
        "training": {
            "seed": seed,
            "total_timesteps": steps,
            "experiment_name": f"seed_{seed}",
            "eval_frequency": max(steps // 10, 1000),
            "save_frequency": max(steps // 5, 5000),
            "log_frequency": max(steps // 20, 500),
        },
        "paths": {
            "checkpoints_dir": str(output_dir / "checkpoints"),
            "results_dir": str(output_dir),
            "logs_dir": str(output_dir / "logs"),
            "diagnostics_dir": str(output_dir / "diagnostics"),
        },
    }
    config = ConfigLoader(config_dir).load_all(overrides=overrides)

    trainer = Trainer(config, use_synthetic_data=True)
    trainer.train()

    ckpt_dir = (
        Path(config.paths.checkpoints_dir)
        / config.training.experiment_name
        / "best"
    )
    return str(ckpt_dir) if ckpt_dir.exists() else None


def _eval_one_seed(
    config_dir: str,
    checkpoint_path: str | None,
    seed: int,
    n_episodes: int,
) -> dict[str, float]:
    """Evaluate one seed and return key metrics.

    Args:
        config_dir: Config directory.
        checkpoint_path: Checkpoint to load (None = untrained).
        seed: Evaluation seed.
        n_episodes: Number of eval episodes.

    Returns:
        Dict of metric name → float value.
    """
    config = ConfigLoader(config_dir).load_all()
    evaluator = Evaluator(config, checkpoint_path=checkpoint_path,
                          use_synthetic_data=True)
    result = evaluator.evaluate(n_episodes=n_episodes, seed=seed)
    return {
        "mean_return": result.mean_return,
        "std_return": result.std_return,
        "mean_soh": result.mean_soh,
        "ev_satisfaction": result.mean_ev_satisfaction_rate,
        "pv_utilisation": result.mean_pv_utilisation_rate,
        "peak_violations": result.mean_peak_violations,
    }


def _aggregate(rows: list[dict[str, float]]) -> dict[str, Any]:
    """Aggregate a list of per-seed metric dicts into mean ± std.

    Args:
        rows: One dict per seed with the same keys.

    Returns:
        Dict with {metric_mean, metric_std, metric_min, metric_max} entries.
    """
    if not rows:
        return {}
    keys = list(rows[0].keys())
    agg: dict[str, Any] = {}
    for k in keys:
        vals = [r[k] for r in rows]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
        agg[f"{k}_min"] = float(np.min(vals))
        agg[f"{k}_max"] = float(np.max(vals))
    return agg


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    seeds = _resolve_seeds(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Multi-seed validation: %d seeds %s", len(seeds), seeds)

    seed_results: list[dict[str, float]] = []
    per_seed_records: list[dict[str, Any]] = []

    for i, seed in enumerate(seeds):
        logger.info("[%d/%d] Seed %d …", i + 1, len(seeds), seed)

        checkpoint_path: str | None = None
        if not args.eval_only:
            seed_out = out_dir / f"seed_{seed}"
            seed_out.mkdir(parents=True, exist_ok=True)
            try:
                checkpoint_path = _train_one_seed(
                    args.config_dir, seed, args.steps, seed_out
                )
                logger.info("  Training done. Checkpoint: %s", checkpoint_path)
            except Exception as exc:
                logger.error("  Training failed for seed %d: %s", seed, exc)
                continue
        else:
            # Look for existing checkpoint
            candidate = Path(args.checkpoints_dir) / f"seed_{seed}" / "best"
            checkpoint_path = str(candidate) if candidate.exists() else None

        try:
            metrics = _eval_one_seed(
                args.config_dir, checkpoint_path, seed, args.n_eval_episodes
            )
            metrics["seed"] = float(seed)
            seed_results.append(metrics)
            per_seed_records.append({"seed": seed, **metrics})
            logger.info(
                "  Eval: return=%.4f, soh=%.4f, sat=%.3f",
                metrics["mean_return"],
                metrics["mean_soh"],
                metrics["ev_satisfaction"],
            )
        except Exception as exc:
            logger.error("  Evaluation failed for seed %d: %s", seed, exc)

    if not seed_results:
        logger.error("No seeds completed successfully.")
        return 1

    agg = _aggregate(seed_results)

    # Print summary
    logger.info("=" * 65)
    logger.info("Multi-Seed Summary  (%d seeds)", len(seed_results))
    logger.info("-" * 65)
    for metric in ["mean_return", "mean_soh", "ev_satisfaction",
                   "pv_utilisation", "peak_violations"]:
        m = agg.get(f"{metric}_mean", float("nan"))
        s = agg.get(f"{metric}_std", float("nan"))
        logger.info("  %-25s : %.4f ± %.4f", metric, m, s)
    logger.info("=" * 65)

    # Save results
    output = {
        "n_seeds": len(seed_results),
        "seeds": seeds,
        "per_seed": per_seed_records,
        "aggregate": agg,
    }
    out_path = out_dir / "multi_seed_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    logger.info("Multi-seed results saved to %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
