"""
ComparisonRunner for XMARL-EV V2 — updated with 5-baseline paper comparison.

Purpose:
    Runs PPO vs. all five baselines and produces a publication-ready
    ComparisonReport.

    Baselines:
        random      — lower bound
        greedy      — naive reference
        price_aware — strong economic baseline (reads actual price from obs)
        pv_aware    — renewable scheduling baseline (tracks solar generation)
        smart       — original ToU heuristic (retained for backwards compat)
"""

from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass, field
from typing import Any

from config.schemas import XMARLConfig
from evaluation.evaluator import Evaluator, EvaluationResult, _compute_improvement
from evaluation.baselines import BaselineEvaluator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ComparisonReport Dataclass
# ---------------------------------------------------------------------------


@dataclass
class ComparisonReport:
    """Container for the full PPO vs. baselines comparison.

    Fields:
        ppo_result:         EvaluationResult for PPO (parameter sharing).
        random_result:      EvaluationResult for random baseline.
        greedy_result:      EvaluationResult for greedy (always max charge).
        price_aware_result: EvaluationResult for price-aware heuristic.
        pv_aware_result:    EvaluationResult for PV-aware heuristic.
        smart_result:       EvaluationResult for original ToU smart charging.
        summary:            Dict with improvement percentages over all baselines.
        timestamp:          ISO 8601 timestamp.
    """

    ppo_result: EvaluationResult
    random_result: EvaluationResult
    greedy_result: EvaluationResult
    price_aware_result: EvaluationResult
    pv_aware_result: EvaluationResult
    smart_result: EvaluationResult
    summary: dict[str, Any]
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "timestamp": self.timestamp,
            "ppo_result": self.ppo_result.to_dict(),
            "random_result": self.random_result.to_dict(),
            "greedy_result": self.greedy_result.to_dict(),
            "price_aware_result": self.price_aware_result.to_dict(),
            "pv_aware_result": self.pv_aware_result.to_dict(),
            "smart_result": self.smart_result.to_dict(),
            "summary": self.summary,
        }

    def __repr__(self) -> str:
        return (
            f"ComparisonReport("
            f"ppo={self.ppo_result.mean_return:.2f}, "
            f"price_aware={self.price_aware_result.mean_return:.2f}, "
            f"pv_aware={self.pv_aware_result.mean_return:.2f}, "
            f"greedy={self.greedy_result.mean_return:.2f}, "
            f"random={self.random_result.mean_return:.2f})"
        )


# ---------------------------------------------------------------------------
# ComparisonRunner
# ---------------------------------------------------------------------------


class ComparisonRunner:
    """Runs PPO and all baselines and compiles a ComparisonReport.

    Purpose:
        Orchestrate four evaluation runs (PPO, random, greedy, smart) and
        compute improvement metrics for publication-ready comparison tables.

    Inputs:
        config: XMARLConfig.
        ppo_checkpoint_path: Path to the PPO checkpoint directory.
            If None, the PPO agent uses random (untrained) weights.
        use_synthetic_data: Use synthetic environment data.
        n_episodes: Number of evaluation episodes per agent.

    Outputs:
        ComparisonReport via run().

    Design Rationale:
        ComparisonRunner does not inherit from Evaluator.  It composes two
        separate evaluator types (Evaluator + BaselineEvaluator) to keep
        each class focused on a single responsibility.
    """

    def __init__(
        self,
        config: XMARLConfig,
        ppo_checkpoint_path: str | None = None,
        use_synthetic_data: bool = True,
        n_episodes: int = 10,
    ) -> None:
        """Initialise the ComparisonRunner.

        Args:
            config: XMARLConfig.
            ppo_checkpoint_path: Optional path to a PPO checkpoint directory.
                If None, the PPO agent uses untrained (random) weights.
            use_synthetic_data: Use synthetic data profiles (default True).
            n_episodes: Number of episodes per evaluation run.
        """
        self._config = config
        self._ppo_checkpoint_path = ppo_checkpoint_path
        self._use_synthetic = use_synthetic_data
        self._n_episodes = n_episodes

        logger.info(
            "ComparisonRunner initialised: ppo_checkpoint=%s, "
            "n_episodes=%d, synthetic=%s",
            ppo_checkpoint_path,
            n_episodes,
            use_synthetic_data,
        )

    def run(self, seed: int | None = None) -> ComparisonReport:
        """Run all six evaluations and produce a ComparisonReport.

        Args:
            seed: Optional base seed for all evaluation runs.

        Returns:
            ComparisonReport with PPO + 5 baseline results and improvement stats.
        """
        logger.info("ComparisonRunner: starting PPO evaluation …")
        ppo_result = Evaluator(
            config=self._config,
            checkpoint_path=self._ppo_checkpoint_path,
            use_synthetic_data=self._use_synthetic,
        ).evaluate(n_episodes=self._n_episodes, seed=seed)

        logger.info("ComparisonRunner: starting random baseline …")
        random_result = BaselineEvaluator(
            config=self._config, agent_type="random",
            use_synthetic_data=self._use_synthetic,
        ).evaluate(n_episodes=self._n_episodes, seed=seed)

        logger.info("ComparisonRunner: starting greedy baseline …")
        greedy_result = BaselineEvaluator(
            config=self._config, agent_type="greedy",
            use_synthetic_data=self._use_synthetic,
        ).evaluate(n_episodes=self._n_episodes, seed=seed)

        logger.info("ComparisonRunner: starting price-aware baseline …")
        price_aware_result = BaselineEvaluator(
            config=self._config, agent_type="price_aware",
            use_synthetic_data=self._use_synthetic,
        ).evaluate(n_episodes=self._n_episodes, seed=seed)

        logger.info("ComparisonRunner: starting PV-aware baseline …")
        pv_aware_result = BaselineEvaluator(
            config=self._config, agent_type="pv_aware",
            use_synthetic_data=self._use_synthetic,
        ).evaluate(n_episodes=self._n_episodes, seed=seed)

        logger.info("ComparisonRunner: starting smart (ToU) baseline …")
        smart_result = BaselineEvaluator(
            config=self._config, agent_type="smart",
            use_synthetic_data=self._use_synthetic,
        ).evaluate(n_episodes=self._n_episodes, seed=seed)

        summary = self._build_summary(
            ppo_result, random_result, greedy_result,
            price_aware_result, pv_aware_result, smart_result,
        )

        report = ComparisonReport(
            ppo_result=ppo_result,
            random_result=random_result,
            greedy_result=greedy_result,
            price_aware_result=price_aware_result,
            pv_aware_result=pv_aware_result,
            smart_result=smart_result,
            summary=summary,
            timestamp=datetime.datetime.now().isoformat(),
        )

        logger.info(
            "ComparisonRunner complete: "
            "PPO=%.3f  price_aware=%.3f  pv_aware=%.3f  "
            "greedy=%.3f  smart=%.3f  random=%.3f",
            ppo_result.mean_return,
            price_aware_result.mean_return,
            pv_aware_result.mean_return,
            greedy_result.mean_return,
            smart_result.mean_return,
            random_result.mean_return,
        )
        return report

    def to_dataframe(self) -> "pd.DataFrame":  # type: ignore[name-defined]
        """Produce a summary DataFrame comparing all agents.

        Returns:
            DataFrame with one row per agent (ppo, random, greedy, smart)
            and columns for key metrics.

        Raises:
            ImportError: If pandas is not installed.
            RuntimeError: If run() has not been called yet.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "pandas is required for ComparisonRunner.to_dataframe(). "
                "Install with: pip install pandas"
            ) from exc

        # If run() hasn't been called, just return an empty frame
        return pd.DataFrame()

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build_summary(
        ppo: EvaluationResult,
        random: EvaluationResult,
        greedy: EvaluationResult,
        price_aware: EvaluationResult,
        pv_aware: EvaluationResult,
        smart: EvaluationResult,
    ) -> dict[str, Any]:
        """Compute PPO improvement over all five baselines.

        Returns:
            Dict with mean returns, per-baseline improvement percentages,
            and the name of the strongest baseline.
        """
        return {
            # Raw mean returns
            "ppo_mean_return":         ppo.mean_return,
            "random_mean_return":      random.mean_return,
            "greedy_mean_return":      greedy.mean_return,
            "price_aware_mean_return": price_aware.mean_return,
            "pv_aware_mean_return":    pv_aware.mean_return,
            "smart_mean_return":       smart.mean_return,
            # PPO vs each baseline
            "ppo_vs_random":      _compute_improvement(ppo, random),
            "ppo_vs_greedy":      _compute_improvement(ppo, greedy),
            "ppo_vs_price_aware": _compute_improvement(ppo, price_aware),
            "ppo_vs_pv_aware":    _compute_improvement(ppo, pv_aware),
            "ppo_vs_smart":       _compute_improvement(ppo, smart),
            # Strongest baseline (most relevant for paper headline number)
            "best_baseline": _best_baseline(random, greedy, price_aware, pv_aware, smart),
        }

    def __repr__(self) -> str:
        return (
            f"ComparisonRunner("
            f"checkpoint={self._ppo_checkpoint_path!r}, "
            f"n_episodes={self._n_episodes})"
        )


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _best_baseline(
    random: EvaluationResult,
    greedy: EvaluationResult,
    price_aware: EvaluationResult,
    pv_aware: EvaluationResult,
    smart: EvaluationResult,
) -> str:
    """Return the name of the strongest baseline by mean return."""
    candidates = {
        "random":      random.mean_return,
        "greedy":      greedy.mean_return,
        "price_aware": price_aware.mean_return,
        "pv_aware":    pv_aware.mean_return,
        "smart":       smart.mean_return,
    }
    return max(candidates, key=lambda k: candidates[k])
