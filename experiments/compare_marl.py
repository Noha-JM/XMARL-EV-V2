"""
XMARL-EV V2 — MARL Comparison Experiment (Phase 12).

Purpose:
    Compare parameter-sharing MARL (single shared PPO agent) vs.
    independent-learner MARL (one PPO agent per station) on the same
    environment and training budget.

    This addresses the multi-agent aspect of the research and provides
    the MARL comparison table required for the paper.

Usage:
    python experiments/compare_marl.py --steps 200000 --n-eval-episodes 10
    python experiments/compare_marl.py --output-dir results/marl_comparison
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import ConfigLoader
from training.trainer import Trainer
from evaluation.evaluator import Evaluator

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="XMARL-EV V2: Parameter-sharing vs Independent-learner MARL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--n-eval-episodes", type=int, default=10, dest="n_eval_episodes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="results/marl_comparison",
                   dest="output_dir")
    p.add_argument("--config-dir", type=str, default="config", dest="config_dir")
    p.add_argument("--skip-training", action="store_true", default=False,
                   dest="skip_training",
                   help="Skip training and use existing checkpoints if available.")
    p.add_argument("--log-level", type=str, default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def _train_and_eval(
    config_dir: str,
    experiment_name: str,
    parameter_sharing: bool,
    steps: int,
    n_eval: int,
    seed: int,
    out_dir: Path,
    skip_training: bool = False,
) -> dict[str, Any]:
    """Train one MARL variant and evaluate it.

    Args:
        config_dir: Config directory.
        experiment_name: Unique experiment name (used for checkpoint dir).
        parameter_sharing: True = shared agent, False = independent.
        steps: Training steps.
        n_eval: Evaluation episodes.
        seed: Random seed.
        out_dir: Output directory.
        skip_training: If True, skip training and look for existing checkpoint.

    Returns:
        Dict with mode, training summary, and evaluation metrics.
    """
    overrides = {
        "training": {
            "seed": seed,
            "total_timesteps": steps,
            "experiment_name": experiment_name,
            "eval_frequency": max(steps // 10, 1000),
            "save_frequency": max(steps // 5, 5000),
            "log_frequency": max(steps // 20, 500),
        },
        "paths": {
            "checkpoints_dir": str(out_dir / "checkpoints"),
            "results_dir": str(out_dir),
            "logs_dir": str(out_dir / "logs"),
            "diagnostics_dir": str(out_dir / "diagnostics"),
        },
    }

    config = ConfigLoader(config_dir).load_all(overrides=overrides)
    training_summary: dict[str, Any] = {}

    if not skip_training:
        trainer = Trainer(config, use_synthetic_data=True,
                         parameter_sharing=parameter_sharing)
        training_summary = trainer.train()
        logger.info(
            "  Training complete: return=%.4f, steps=%d",
            training_summary.get("best_eval_return", float("nan")),
            training_summary.get("total_steps", 0),
        )

    # Find best checkpoint
    ckpt_dir = (
        Path(config.paths.checkpoints_dir) / experiment_name / "best"
    )
    ckpt_path = str(ckpt_dir) if ckpt_dir.exists() else None

    # Evaluate
    evaluator = Evaluator(
        config,
        checkpoint_path=ckpt_path,
        use_synthetic_data=True,
        parameter_sharing=parameter_sharing,
    )
    result = evaluator.evaluate(n_episodes=n_eval, seed=seed)

    return {
        "mode": "parameter_sharing" if parameter_sharing else "independent_learner",
        "experiment_name": experiment_name,
        "checkpoint_path": ckpt_path,
        "training_summary": training_summary,
        "eval_mean_return": result.mean_return,
        "eval_std_return": result.std_return,
        "eval_mean_soh": result.mean_soh,
        "eval_ev_satisfaction": result.mean_ev_satisfaction_rate,
        "eval_pv_utilisation": result.mean_pv_utilisation_rate,
        "eval_peak_violations": result.mean_peak_violations,
        "reward_contribution_means": result.contribution_means,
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

    results = []

    for sharing, name in [(True, "param_sharing"), (False, "independent")]:
        logger.info("Running: %s …", name)
        try:
            row = _train_and_eval(
                config_dir=args.config_dir,
                experiment_name=name,
                parameter_sharing=sharing,
                steps=args.steps,
                n_eval=args.n_eval_episodes,
                seed=args.seed,
                out_dir=out_dir / name,
                skip_training=args.skip_training,
            )
            results.append(row)
        except Exception as exc:
            logger.error("  %s failed: %s", name, exc)

    if len(results) < 2:
        logger.error("Both MARL modes must complete for comparison.")
        return 1

    ps = next(r for r in results if r["mode"] == "parameter_sharing")
    il = next(r for r in results if r["mode"] == "independent_learner")

    # Compute improvement of parameter-sharing over independent
    def _pct(a: float, b: float) -> float:
        return (a - b) / (abs(b) + 1e-8) * 100.0

    comparison = {
        "return_improvement_pct": _pct(ps["eval_mean_return"], il["eval_mean_return"]),
        "soh_improvement_pct": _pct(ps["eval_mean_soh"], il["eval_mean_soh"]),
        "ev_satisfaction_improvement_pct": _pct(
            ps["eval_ev_satisfaction"], il["eval_ev_satisfaction"]
        ),
    }

    logger.info("=" * 70)
    logger.info("MARL Comparison Results")
    logger.info("-" * 70)
    for row in results:
        logger.info(
            "  %-22s  return=%.4f ± %.4f  soh=%.4f  sat=%.3f",
            row["mode"],
            row["eval_mean_return"],
            row["eval_std_return"],
            row["eval_mean_soh"],
            row["eval_ev_satisfaction"],
        )
    logger.info("-" * 70)
    logger.info("  PS vs IL return improvement : %.2f%%",
                comparison["return_improvement_pct"])
    logger.info("=" * 70)

    output = {
        "results": results,
        "comparison_param_sharing_vs_independent": comparison,
    }
    out_path = out_dir / "marl_comparison.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    logger.info("MARL comparison saved to %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
