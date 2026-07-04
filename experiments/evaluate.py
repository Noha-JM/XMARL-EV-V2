"""
XMARL-EV V2 — Evaluation Entry Point (Phase 10).

Purpose:
    Production CLI script for evaluating a trained PPO checkpoint against
    optional baselines.  Wires together ConfigLoader, Evaluator,
    BaselineEvaluator, and ComparisonRunner.

Usage:
    # Evaluate a specific checkpoint (10 episodes by default):
    python experiments/evaluate.py --checkpoint results/checkpoints/baseline/best

    # More episodes for reliable statistics:
    python experiments/evaluate.py --checkpoint results/checkpoints/baseline/best --n-episodes 50

    # Compare against all baselines:
    python experiments/evaluate.py --checkpoint results/checkpoints/baseline/best --compare-baselines

    # Random-policy baseline (untrained agent):
    python experiments/evaluate.py --no-checkpoint --n-episodes 20

    # Save results to a directory:
    python experiments/evaluate.py --checkpoint results/checkpoints/baseline/best --output-dir results/eval

    # Use real data from disk:
    python experiments/evaluate.py --checkpoint results/checkpoints/baseline/best --use-real-data

Design Rationale:
    - The script itself is thin: all logic lives in Evaluator, BaselineEvaluator,
      and ComparisonRunner.
    - Exit code 0 = success, 1 = failure.
    - No print() calls — all output via logging so it integrates with log
      capture in automated pipelines.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Bootstrap: add project root to sys.path so the script runs from any dir
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import ConfigLoader
from evaluation.evaluator import Evaluator
from evaluation.baselines import BaselineEvaluator
from evaluation.comparison import ComparisonRunner

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the evaluation entry-point.

    Returns:
        Configured ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        description="XMARL-EV V2: PPO Evaluation Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- Checkpoint --------------------------------------------------
    ckpt_group = parser.add_mutually_exclusive_group()
    ckpt_group.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to checkpoint directory (produced by Checkpointer).",
    )
    ckpt_group.add_argument(
        "--no-checkpoint",
        action="store_true",
        default=False,
        dest="no_checkpoint",
        help="Run with an untrained (random-weights) agent as the random policy baseline.",
    )

    # ---- Evaluation settings -----------------------------------------
    parser.add_argument(
        "--n-episodes",
        type=int,
        default=10,
        dest="n_episodes",
        help="Number of evaluation episodes.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for evaluation reproducibility.",
    )

    # ---- Comparison --------------------------------------------------
    parser.add_argument(
        "--compare-baselines",
        action="store_true",
        default=False,
        dest="compare_baselines",
        help="Run random, greedy, and smart baselines in addition to PPO.",
    )

    # ---- Output ------------------------------------------------------
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        dest="output_dir",
        metavar="PATH",
        help="Directory to save JSON result files.  Skipped if not provided.",
    )

    # ---- Data mode ---------------------------------------------------
    parser.add_argument(
        "--use-real-data",
        action="store_true",
        default=False,
        dest="use_real_data",
        help="Load real data from disk (requires data files in data/).  "
             "Default: synthetic profiles.",
    )

    # ---- Config dir --------------------------------------------------
    parser.add_argument(
        "--config-dir",
        type=str,
        default="config",
        dest="config_dir",
        help="Path to the config/ directory.",
    )

    # ---- Logging -----------------------------------------------------
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console log level.",
    )

    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    """Main evaluation entry-point.

    Returns:
        0 on success, 1 on failure.
    """
    parser = build_parser()
    args = parser.parse_args()

    # ---- Setup logging -----------------------------------------------
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    # ---- Load configuration ------------------------------------------
    try:
        loader = ConfigLoader(config_dir=args.config_dir)
        config = loader.load_all()
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Failed to load configuration: %s", exc)
        return 1

    use_synthetic = not args.use_real_data
    checkpoint_path = args.checkpoint if not args.no_checkpoint else None

    logger.info("=" * 65)
    logger.info("XMARL-EV V2 — Evaluation Run")
    logger.info("  Checkpoint    : %s", checkpoint_path or "(none — untrained agent)")
    logger.info("  n_episodes    : %d", args.n_episodes)
    logger.info("  seed          : %s", args.seed)
    logger.info("  compare       : %s", args.compare_baselines)
    logger.info("  real data     : %s", args.use_real_data)
    logger.info("=" * 65)

    try:
        if args.compare_baselines:
            # ---- Run full comparison ----------------------------------
            runner = ComparisonRunner(
                config=config,
                ppo_checkpoint_path=checkpoint_path,
                use_synthetic_data=use_synthetic,
                n_episodes=args.n_episodes,
            )
            report = runner.run(seed=args.seed)

            # Print summary table
            summary = report.summary
            logger.info("=" * 65)
            logger.info("Comparison Summary")
            logger.info(
                "  PPO mean return    : %.4f", summary["ppo_mean_return"]
            )
            logger.info(
                "  Random mean return : %.4f", summary["random_mean_return"]
            )
            logger.info(
                "  Greedy mean return : %.4f", summary["greedy_mean_return"]
            )
            logger.info(
                "  Smart mean return  : %.4f", summary["smart_mean_return"]
            )
            logger.info(
                "  Best baseline      : %s", summary["best_baseline"]
            )
            vs_best_name = f"ppo_vs_{summary['best_baseline']}"
            if vs_best_name in summary:
                vs_best = summary[vs_best_name]
                logger.info(
                    "  PPO vs best baseline return improvement: %.2f%%",
                    vs_best["return_improvement_pct"],
                )
            logger.info("=" * 65)

            # Save results if requested
            if args.output_dir is not None:
                out_dir = Path(args.output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                report_path = out_dir / "comparison_report.json"
                with open(report_path, "w", encoding="utf-8") as fh:
                    json.dump(report.to_dict(), fh, indent=2)
                logger.info("Comparison report saved to %s", report_path)

        else:
            # ---- Run single PPO evaluation ---------------------------
            evaluator = Evaluator(
                config=config,
                checkpoint_path=checkpoint_path,
                use_synthetic_data=use_synthetic,
            )
            result = evaluator.evaluate(
                n_episodes=args.n_episodes,
                seed=args.seed,
            )

            logger.info("=" * 65)
            logger.info("Evaluation Results")
            logger.info("  mean_return         : %.4f ± %.4f", result.mean_return, result.std_return)
            logger.info("  min / max return    : %.4f / %.4f", result.min_return, result.max_return)
            logger.info("  mean_soh            : %.4f", result.mean_soh)
            logger.info("  ev_satisfaction     : %.3f", result.mean_ev_satisfaction_rate)
            logger.info("  pv_utilisation      : %.3f", result.mean_pv_utilisation_rate)
            logger.info("  peak_violations     : %.1f", result.mean_peak_violations)
            logger.info("=" * 65)

            if args.output_dir is not None:
                out_dir = Path(args.output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                result_path = out_dir / "evaluation_result.json"
                evaluator.save_results(str(result_path))

    except KeyboardInterrupt:
        logger.warning("Evaluation interrupted by user.")
        return 0
    except Exception as exc:
        logger.exception("Evaluation failed: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
