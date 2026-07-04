"""
evaluation package — XMARL-EV V2.

Modules:
    evaluator    — Evaluator (deterministic episode rollout + metric collection)
    baselines    — RandomAgent, GreedyChargeAgent, PriceAwareAgent,
                   PVAwareAgent, SmartChargingAgent, BaselineEvaluator
    comparison   — ComparisonRunner, ComparisonReport (5-baseline paper comparison)

Exports:
    Evaluator, EvaluationResult
    RandomAgent, GreedyChargeAgent, PriceAwareAgent, PVAwareAgent, SmartChargingAgent
    BaselineEvaluator
    ComparisonRunner, ComparisonReport
"""

from evaluation.evaluator import Evaluator, EvaluationResult
from evaluation.baselines import (
    BaselineEvaluator,
    RandomAgent,
    GreedyChargeAgent,
    PriceAwareAgent,
    PVAwareAgent,
    SmartChargingAgent,
)
from evaluation.comparison import ComparisonRunner, ComparisonReport

__all__ = [
    "Evaluator",
    "EvaluationResult",
    "RandomAgent",
    "GreedyChargeAgent",
    "PriceAwareAgent",
    "PVAwareAgent",
    "SmartChargingAgent",
    "BaselineEvaluator",
    "ComparisonRunner",
    "ComparisonReport",
]
