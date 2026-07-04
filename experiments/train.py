"""
XMARL-EV V2 — Training Entry Point.

Purpose:
    Production CLI script for launching a full PPO training run.
    Wires together ConfigLoader, SeedManager, logging setup, Trainer,
    and post-training export.

Usage:
    # Train with default config:
    python experiments/train.py

    # Override specific hyperparameters:
    python experiments/train.py --experiment baseline_run --seed 7 --steps 500000

    # Override reward degradation weight:
    python experiments/train.py --reward.degradation.weight 3.0

    # Use real data (requires data files):
    python experiments/train.py --use-real-data

    # Enable W&B tracking:
    python experiments/train.py --use-wandb

    # Independent-learner MARL (separate agent per station):
    python experiments/train.py --no-parameter-sharing

    # Resume from checkpoint:
    python experiments/train.py --resume results/checkpoints/baseline/step_50000

Design Rationale:
    - All hyperparameters live in YAML config files; this script only
      exposes the most common overrides as CLI flags.
    - Full YAML override capability is available for sweeps / ablations.
    - The script itself is thin — all logic lives in Trainer and sub-modules.
    - Exit code 0 = success, non-zero = failure (important for HPC job arrays).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Bootstrap: add project root to path so the script runs from any directory
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import ConfigLoader
from utils.logger_setup import setup_logging, configure_third_party_loggers
from utils.seed_manager import SeedManager
from training.trainer import Trainer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the training entry-point.

    Returns:
        Configured ``ArgumentParser``.
    """
    parser = argparse.ArgumentParser(
        description="XMARL-EV V2: PPO Training Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- Experiment identity ------------------------------------------
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Experiment name (overrides training_config.yaml). "
             "Used as checkpoint dir and log file prefix.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Master random seed (overrides training_config.yaml).",
    )

    # ---- Training schedule --------------------------------------------
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        dest="total_timesteps",
        help="Total environment steps (overrides training_config.yaml).",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=None,
        help="Evaluate every N steps.",
    )
    parser.add_argument(
        "--save-freq",
        type=int,
        default=None,
        help="Save checkpoint every N steps.",
    )
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=None,
        dest="early_stopping_patience",
        help="Stop if eval return does not improve for N evaluations.",
    )

    # ---- MARL mode ----------------------------------------------------
    parser.add_argument(
        "--no-parameter-sharing",
        action="store_true",
        default=False,
        dest="no_parameter_sharing",
        help="Use independent-learner MARL (separate agent per station).",
    )

    # ---- Data mode ----------------------------------------------------
    parser.add_argument(
        "--use-real-data",
        action="store_true",
        default=False,
        dest="use_real_data",
        help="Load real data from disk (requires data files in data/).  "
             "Default: synthetic profiles.",
    )

    # ---- Experiment tracking -----------------------------------------
    parser.add_argument(
        "--use-wandb",
        action="store_true",
        default=False,
        dest="use_wandb",
        help="Enable Weights & Biases tracking.",
    )

    # ---- Resume -------------------------------------------------------
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        dest="resume_from",
        help="Path to checkpoint directory to resume training from.",
    )

    # ---- Hardware -----------------------------------------------------
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cpu", "cuda", "mps"],
        help="PyTorch device (overrides training_config.yaml).",
    )

    # ---- Logging ------------------------------------------------------
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console log level.",
    )

    # ---- Config dir ---------------------------------------------------
    parser.add_argument(
        "--config-dir",
        type=str,
        default="config",
        dest="config_dir",
        help="Path to the config/ directory.",
    )

    return parser


def build_overrides(args: argparse.Namespace) -> dict:
    """Convert CLI arguments to a nested override dict for ConfigLoader.

    Args:
        args: Parsed argument namespace.

    Returns:
        Nested dict compatible with ``ConfigLoader.load_all(overrides=...)``.
    """
    training_overrides: dict = {}
    if args.experiment is not None:
        training_overrides["experiment_name"] = args.experiment
    if args.seed is not None:
        training_overrides["seed"] = args.seed
    if args.total_timesteps is not None:
        training_overrides["total_timesteps"] = args.total_timesteps
    if args.eval_freq is not None:
        training_overrides["eval_frequency"] = args.eval_freq
    if args.save_freq is not None:
        training_overrides["save_frequency"] = args.save_freq
    if args.early_stopping_patience is not None:
        training_overrides["early_stopping_patience"] = args.early_stopping_patience
    if args.use_wandb:
        training_overrides["use_wandb"] = True
    if args.resume_from is not None:
        training_overrides["resume_from"] = args.resume_from
    if args.device is not None:
        training_overrides["device"] = args.device

    overrides: dict = {}
    if training_overrides:
        overrides["training"] = training_overrides
    return overrides


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    """Main training entry-point.

    Returns:
        0 on success, 1 on failure.
    """
    parser = build_parser()
    args = parser.parse_args()

    # ---- Load configuration ------------------------------------------
    try:
        loader = ConfigLoader(config_dir=args.config_dir)
        overrides = build_overrides(args)
        config = loader.load_all(overrides=overrides)
    except (FileNotFoundError, ValueError) as exc:
        # Can't log yet — print to stderr and exit
        print(f"[ERROR] Failed to load configuration: {exc}", file=sys.stderr)
        return 1

    # ---- Setup logging -----------------------------------------------
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    setup_logging(
    log_dir=config.paths.logs_dir,
    experiment_name=config.training.experiment_name,
    console_level=log_level,
    file_level=logging.DEBUG,
    )

    print("DEBUG 1: setup_logging finished")

    configure_third_party_loggers(level=logging.WARNING)

    print("DEBUG 2: third-party loggers configured")

    logger.info("DEBUG 3: logger is working")

    print("DEBUG 4: about to print training header")

    logger.info("=" * 65)
    logger.info("XMARL-EV V2 — Training Run")
    logger.info("  Experiment : %s", config.training.experiment_name)
    logger.info("  Seed       : %d", config.training.seed)
    logger.info("  Steps      : %d", config.training.total_timesteps)
    logger.info("  Device     : %s", config.training.device)
    logger.info("  Sharing    : %s", not args.no_parameter_sharing)
    logger.info("  Real data  : %s", args.use_real_data)
    logger.info("  W&B        : %s", config.training.use_wandb)
    logger.info("=" * 65)
    

    # ---- Build and run Trainer ----------------------------------------
    # ---- Build and run Trainer ----------------------------------------
    try:
        trainer = Trainer(
            config=config,
            use_synthetic_data=not args.use_real_data,
            parameter_sharing=not args.no_parameter_sharing,
        )

        summary = trainer.train()

    except KeyboardInterrupt:
        logger.warning("Training interrupted by user (KeyboardInterrupt).")
        return 0

    except Exception as exc:
        logger.exception("Training failed with unhandled exception: %s", exc)
        return 1
    # ---- Post-training exports ----------------------------------------
    try:
        trainer.save_results()
        trainer.save_diagnostics()
    except Exception as exc:
        logger.warning("Post-training export failed: %s", exc)

    
    diag_summary = trainer.train_env.diagnostics.summary_report()
    
    # ---- Final report ------------------------------------------------
    logger.info("=" * 65)
    logger.info("Training complete.")
    logger.info("  Total steps  : %d", summary["total_steps"])
    logger.info("  Total episodes: %d", summary["total_episodes"])
    logger.info("  Elapsed      : %.1f s", summary["elapsed_seconds"])
    logger.info(
        "  Throughput   : %.0f steps/s",
        summary["steps_per_second"],
    )
    logger.info("  Best eval return: %.4f", summary["best_eval_return"])
    logger.info("=" * 65)

    # Print diagnostics summary to console for paper appendix
    diag_summary = trainer.train_env.diagnostics.summary_report()
    logger.info("\n%s", diag_summary)

    return 0


if __name__ == "__main__":
    sys.exit(main())
