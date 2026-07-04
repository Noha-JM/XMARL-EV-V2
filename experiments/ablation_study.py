"""
XMARL-EV V2 — Reward Component Ablation Study (Phase 12).

Purpose:
    Systematically disable one reward component at a time and measure the
    impact on evaluation metrics.  This quantifies each component's
    contribution to the learned policy and supports the paper's ablation table.

Algorithm:
    For each component in {cost, v2g, renewable, degradation, peak, waiting, completion}:
        1. Build config with that component disabled (weight=0, enabled=False).
        2. Run n_episodes evaluation with the PPO checkpoint.
        3. Record mean_return, mean_soh, ev_satisfaction, contribution stats.
    Also run the full-model (no ablation) as the baseline row.

Usage:
    python experiments/ablation_study.py --checkpoint results/checkpoints/baseline/best
    python experiments/ablation_study.py --n-episodes 10 --output-dir results/ablation
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import ConfigLoader
from config.schemas import XMARLConfig, RewardComponentConfig
from evaluation.evaluator import Evaluator
from environment.reward_normalizer import COMPONENT_NAMES

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="XMARL-EV V2: Reward Component Ablation Study",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--n-episodes", type=int, default=10, dest="n_episodes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="results/ablation",
                   dest="output_dir")
    p.add_argument("--config-dir", type=str, default="config", dest="config_dir")
    p.add_argument("--log-level", type=str, default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def _disable_component(config: XMARLConfig, component: str) -> XMARLConfig:
    """Return a new config with one reward component disabled.

    Args:
        config: Original XMARLConfig.
        component: Reward component name to disable.

    Returns:
        New XMARLConfig with that component's weight set to 0.
    """
    # Deep-copy the reward config and disable the target component
    new_cfg = deepcopy(config)
    comp_cfg: RewardComponentConfig = getattr(new_cfg.reward, component)
    comp_cfg.enabled = False
    comp_cfg.weight = 0.0
    return new_cfg


def run_ablation(
    base_config: XMARLConfig,
    checkpoint: str | None,
    n_episodes: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Run the full ablation: baseline + one row per disabled component.

    Args:
        base_config: Full-model config (no ablation).
        checkpoint: Checkpoint path or None for untrained agent.
        n_episodes: Episodes per condition.
        seed: Random seed.

    Returns:
        List of result dicts, one per ablation condition.
    """
    rows = []

    # Full model (no ablation)
    logger.info("Running: full model (no ablation) …")
    evaluator = Evaluator(base_config, checkpoint_path=checkpoint,
                          use_synthetic_data=True)
    result = evaluator.evaluate(n_episodes=n_episodes, seed=seed)
    rows.append({
        "condition": "full_model",
        "disabled_component": None,
        "mean_return": result.mean_return,
        "std_return": result.std_return,
        "mean_soh": result.mean_soh,
        "ev_satisfaction": result.mean_ev_satisfaction_rate,
        "pv_utilisation": result.mean_pv_utilisation_rate,
        "peak_violations": result.mean_peak_violations,
        "contributions": result.contribution_means,
    })

    # One ablation per component
    for comp in COMPONENT_NAMES:
        logger.info("Running: ablation (disable '%s') …", comp)
        ablated_cfg = _disable_component(base_config, comp)
        evaluator = Evaluator(ablated_cfg, checkpoint_path=checkpoint,
                              use_synthetic_data=True)
        result = evaluator.evaluate(n_episodes=n_episodes, seed=seed)
        rows.append({
            "condition": f"ablate_{comp}",
            "disabled_component": comp,
            "mean_return": result.mean_return,
            "std_return": result.std_return,
            "mean_soh": result.mean_soh,
            "ev_satisfaction": result.mean_ev_satisfaction_rate,
            "pv_utilisation": result.mean_pv_utilisation_rate,
            "peak_violations": result.mean_peak_violations,
            "contributions": result.contribution_means,
        })

    return rows


def _print_table(rows: list[dict[str, Any]]) -> None:
    """Print ablation results as a formatted table."""
    logger.info("=" * 90)
    logger.info("Ablation Study Results")
    logger.info("%-30s  %10s  %8s  %8s  %8s",
                "Condition", "Return", "SOH", "EV Sat.", "Peak Viol.")
    logger.info("-" * 90)
    for row in rows:
        logger.info(
            "%-30s  %10.4f  %8.4f  %8.3f  %8.1f",
            row["condition"],
            row["mean_return"],
            row["mean_soh"],
            row["ev_satisfaction"],
            row["peak_violations"],
        )
    logger.info("=" * 90)


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        config = ConfigLoader(args.config_dir).load_all()
    except Exception as exc:
        logger.error("Config load failed: %s", exc)
        return 1

    rows = run_ablation(config, args.checkpoint, args.n_episodes, args.seed)
    _print_table(rows)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ablation_results.json"
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2, default=str)
    logger.info("Ablation results saved to %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
