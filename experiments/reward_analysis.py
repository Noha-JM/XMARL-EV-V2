"""
XMARL-EV V2 — Enhanced Reward Analysis (Phase 12, revised).

Purpose:
    Run a short evaluation and produce a comprehensive reward pipeline report:

        1. Per-component raw statistics   (mean, std, min, max, range)
        2. Normaliser state               (count, mean, std per component)
        3. Clip-hit rates                 (fraction of normalised values clipped)
        4. Weighted contribution %        (dominance detection)
        5. Reward entropy                 (balance metric: max = log(7) ≈ 1.946)
        6. Dominance warning              (flag if any component > 50%)

    Output: console table + JSON file + optional diagnostics CSV.

    This report should be run:
        - Before training starts  (to inspect reward scales on a random policy)
        - After training           (to verify balance improved)
        - After any config change  (to validate reward scaling assumptions)

Usage:
    python experiments/reward_analysis.py
    python experiments/reward_analysis.py --n-episodes 20 --checkpoint results/checkpoints/baseline/best
    python experiments/reward_analysis.py --output-dir results/reward_analysis --save-csv
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import ConfigLoader
from evaluation.evaluator import Evaluator
from environment.reward_normalizer import COMPONENT_NAMES
from environment.charging_station_env import ChargingStationEnvironment
from config.schemas import XMARLConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="XMARL-EV V2: Enhanced Reward Component Analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--checkpoint", type=str, default=None,
        help="Checkpoint directory (None = untrained random-weights agent).",
    )
    p.add_argument(
        "--n-episodes", type=int, default=10, dest="n_episodes",
        help="Number of evaluation episodes to run.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output-dir", type=str, default="results/reward_analysis",
        dest="output_dir",
    )
    p.add_argument(
        "--save-csv", action="store_true", default=False, dest="save_csv",
        help="Also write per-episode diagnostics CSV (requires pandas).",
    )
    p.add_argument("--config-dir", type=str, default="config", dest="config_dir")
    p.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return p


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------


def run_reward_analysis(
    config: XMARLConfig,
    checkpoint: str | None,
    n_episodes: int,
    seed: int,
    output_dir: Path,
    save_csv: bool = False,
) -> dict[str, Any]:
    """Run evaluation and collect comprehensive reward pipeline statistics.

    Args:
        config: XMARLConfig.
        checkpoint: Checkpoint path or None (untrained agent).
        n_episodes: Number of evaluation episodes.
        seed: Random seed.
        output_dir: Directory for output files.
        save_csv: Whether to write per-episode diagnostics CSV.

    Returns:
        Full analysis dict (JSON-serialisable).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build a fresh env so we get access to the normaliser after evaluation
    env = ChargingStationEnvironment(
        config=config.env,
        reward_config=config.reward,
        use_synthetic_data=True,
    )

    # Optionally enable per-episode CSV logging before evaluating
    if save_csv:
        csv_path = str(output_dir / "diagnostics_per_episode.csv")
        env.diagnostics.set_csv_output_path(csv_path)

    # Build evaluator re-using the same env instance so its normaliser
    # accumulates statistics as episodes run
    from agents.ppo_agent import PPOAgent
    from training.checkpointer import Checkpointer

    agent = PPOAgent(env.obs_dim, 1, config.agent, device="cpu")
    if checkpoint is not None:
        ckpt_path = Path(checkpoint)
        if ckpt_path.exists():
            ckpt = Checkpointer(base_dir=ckpt_path.parent)
            ckpt.load_from_path(agent, ckpt_path,
                                reward_manager=env.reward_manager)
            logger.info("Checkpoint loaded from %s", checkpoint)
        else:
            logger.warning("Checkpoint not found: %s — using random agent.", checkpoint)

    # Run evaluation episodes directly (so env's own normaliser is populated)
    agent.set_training_mode(False)
    all_returns: list[float] = []

    for ep in range(n_episodes):
        ep_seed = seed + ep
        obs_dict, _ = env.reset(seed=ep_seed)
        ep_return = 0.0

        for t in range(env._T):
            actions = {}
            for s_id in range(env.n_stations):
                obs = obs_dict[s_id]
                action_np, _, _ = agent.select_action(obs, deterministic=True)
                import numpy as np
                actions[s_id] = float(np.clip(action_np[0], -1.0, 1.0))

            obs_dict, rewards, _, _, _ = env.step(actions)
            for r in rewards.values():
                ep_return += r

            if env._done:
                break

        all_returns.append(ep_return)

    # ------------------------------------------------------------------ #
    # Collect statistics from the normaliser (now populated by eval data)  #
    # ------------------------------------------------------------------ #
    import numpy as np
    normalizer = env.reward_manager.normalizer
    extended_stats = normalizer.get_extended_stats()
    entropy = normalizer.reward_entropy()
    max_entropy = math.log(len(COMPONENT_NAMES))  # log(7)
    entropy_fraction = entropy / max_entropy if max_entropy > 0 else 0.0

    # Pull contribution data from the diagnostics logger history
    diag_history = env.diagnostics._history
    contribution_means: dict[str, float] = {}
    raw_mins: dict[str, float] = {}
    raw_maxes: dict[str, float] = {}
    raw_p25: dict[str, float] = {}
    raw_p75: dict[str, float] = {}

    if diag_history:
        for name in COMPONENT_NAMES:
            contrib_vals = [d.contribution_means.get(name, 0.0) for d in diag_history]
            contribution_means[name] = float(np.mean(contrib_vals))
            # Gather raw histograms for percentiles
            all_raw: list[float] = []
            for d in diag_history:
                all_raw.extend(d.raw_histograms.get(name, []))
            if all_raw:
                arr = np.array(all_raw)
                raw_mins[name] = float(arr.min())
                raw_maxes[name] = float(arr.max())
                raw_p25[name] = float(np.percentile(arr, 25))
                raw_p75[name] = float(np.percentile(arr, 75))
            else:
                raw_mins[name] = float("nan")
                raw_maxes[name] = float("nan")
                raw_p25[name] = float("nan")
                raw_p75[name] = float("nan")
    else:
        for name in COMPONENT_NAMES:
            contribution_means[name] = 0.0
            raw_mins[name] = float("nan")
            raw_maxes[name] = float("nan")
            raw_p25[name] = float("nan")
            raw_p75[name] = float("nan")

    # Identify dominant component
    if contribution_means:
        dominant = max(contribution_means, key=lambda k: contribution_means[k])
        dominant_frac = contribution_means[dominant]
        dominance_warning = dominant_frac > config.reward.dominance_warning_threshold
    else:
        dominant = "unknown"
        dominant_frac = 0.0
        dominance_warning = False

    mean_return = float(np.mean(all_returns))
    std_return = float(np.std(all_returns))

    analysis: dict[str, Any] = {
        "n_episodes": n_episodes,
        "mean_return": mean_return,
        "std_return": std_return,
        "reward_entropy_nats": entropy,
        "reward_entropy_fraction_of_max": entropy_fraction,
        "max_entropy_nats": max_entropy,
        "dominant_component": dominant,
        "dominant_fraction": dominant_frac,
        "dominance_warning": dominance_warning,
        "components": {},
    }

    for name in COMPONENT_NAMES:
        stats = extended_stats.get(name, {})
        analysis["components"][name] = {
            # Normaliser state
            "normaliser_count": int(stats.get("count", 0)),
            "normaliser_mean": stats.get("mean", float("nan")),
            "normaliser_std": stats.get("std", float("nan")),
            # Raw value range (from normaliser tracking)
            "raw_min_normaliser": stats.get("raw_min", float("nan")),
            "raw_max_normaliser": stats.get("raw_max", float("nan")),
            "raw_range_normaliser": stats.get("raw_range", float("nan")),
            # Raw value percentiles (from diagnostics histograms)
            "raw_min_ep": raw_mins.get(name, float("nan")),
            "raw_max_ep": raw_maxes.get(name, float("nan")),
            "raw_p25_ep": raw_p25.get(name, float("nan")),
            "raw_p75_ep": raw_p75.get(name, float("nan")),
            # Clip diagnostics
            "clip_range": stats.get("clip_range", float("nan")),
            "clip_hit_rate": stats.get("clip_hit_rate", 0.0),
            # Contribution
            "contribution_mean": contribution_means.get(name, 0.0),
            "weight": getattr(config.reward, name).weight,
            "enabled": getattr(config.reward, name).enabled,
        }

    return analysis


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------


def _print_report(analysis: dict[str, Any]) -> None:
    """Print formatted analysis report to logger."""
    logger.info("")
    logger.info("=" * 82)
    logger.info("  XMARL-EV V2 — Reward Pipeline Analysis  (%d episodes)",
                analysis["n_episodes"])
    logger.info("=" * 82)
    logger.info("  Mean return  : %.4f  (±%.4f)",
                analysis["mean_return"], analysis["std_return"])
    logger.info(
        "  Reward entropy       : %.4f nats  (%.1f%% of max %.4f)",
        analysis["reward_entropy_nats"],
        analysis["reward_entropy_fraction_of_max"] * 100,
        analysis["max_entropy_nats"],
    )
    if analysis["dominance_warning"]:
        logger.warning(
            "  ⚠ DOMINANCE: '%s' = %.1f%% of signal (threshold 50%%)",
            analysis["dominant_component"],
            analysis["dominant_fraction"] * 100,
        )
    else:
        logger.info(
            "  Balance OK: dominant='%s' at %.1f%%",
            analysis["dominant_component"],
            analysis["dominant_fraction"] * 100,
        )
    logger.info("")
    logger.info(
        "  %-13s  %6s  %8s  %8s  %8s  %8s  %8s  %6s  %8s",
        "Component", "Wt", "N.mean", "N.std",
        "Raw.min", "Raw.max", "Clip%", "Contrib%", "Clip_rng",
    )
    logger.info("  " + "-" * 80)

    for name in COMPONENT_NAMES:
        c = analysis["components"][name]
        clip_pct = c["clip_hit_rate"] * 100
        contrib_pct = c["contribution_mean"] * 100
        flag = "⚠" if contrib_pct > 50 else " "
        clip_flag = "⚠" if clip_pct > 10 else " "
        logger.info(
            "  %-13s  %6.2f  %8.4f  %8.4f  %8.4f  %8.4f  %5.1f%%%s  %6.1f%%%s  %8.1f",
            name,
            c["weight"],
            c["normaliser_mean"],
            c["normaliser_std"],
            c["raw_min_ep"] if not _isnan(c["raw_min_ep"]) else 0.0,
            c["raw_max_ep"] if not _isnan(c["raw_max_ep"]) else 0.0,
            clip_pct, clip_flag,
            contrib_pct, flag,
            c["clip_range"] if not _isnan(c["clip_range"]) else 0.0,
        )

    logger.info("  " + "-" * 80)
    logger.info("")
    logger.info("  Normaliser counts (steps observed per component):")
    for name in COMPONENT_NAMES:
        c = analysis["components"][name]
        logger.info("    %-13s : %d", name, c["normaliser_count"])
    logger.info("=" * 82)


def _isnan(v: float) -> bool:
    import math
    try:
        return math.isnan(v)
    except (TypeError, ValueError):
        return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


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

    out_dir = Path(args.output_dir)

    try:
        analysis = run_reward_analysis(
            config=config,
            checkpoint=args.checkpoint,
            n_episodes=args.n_episodes,
            seed=args.seed,
            output_dir=out_dir,
            save_csv=args.save_csv,
        )
    except Exception as exc:
        logger.exception("Reward analysis failed: %s", exc)
        return 1

    _print_report(analysis)

    # Save JSON
    json_path = out_dir / "reward_analysis.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, default=str)
    logger.info("Reward analysis saved to %s", json_path)

    if args.save_csv:
        logger.info(
            "Per-episode diagnostics CSV: %s",
            out_dir / "diagnostics_per_episode.csv",
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
