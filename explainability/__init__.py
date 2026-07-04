"""
explainability package — XMARL-EV V2 — Phase 11.

Modules:
    gradient_attribution  — GradientAttributor (saliency + integrated gradients)
    shap_explainer        — SHAPExplainer (GradientExplainer; optional shap dep)
    counterfactual        — CounterfactualExplainer (minimal perturbation flip)
    feature_importance    — FeatureImportanceAggregator (episode-level ranking)
    decision_logger       — DecisionLogger (per-step XAI artefact log)

All SHAP functionality degrades gracefully when the ``shap`` library is not
installed:  ``SHAPExplainer.shap_available`` returns False, and
``SHAPExplainer.explain()`` raises a clear ImportError with install instructions.

Usage Example:
    from explainability import (
        GradientAttributor,
        SHAPExplainer,
        CounterfactualExplainer,
        FeatureImportanceAggregator,
        DecisionLogger,
    )
"""

from explainability.gradient_attribution import GradientAttributor, AttributionResult
from explainability.shap_explainer import SHAPExplainer, SHAPResult
from explainability.counterfactual import CounterfactualExplainer, CounterfactualResult
from explainability.feature_importance import (
    FeatureImportanceAggregator,
    FeatureImportanceResult,
)
from explainability.decision_logger import DecisionLogger, StepRecord, EpisodeSummary

__all__ = [
    # Gradient attribution
    "GradientAttributor",
    "AttributionResult",
    # SHAP
    "SHAPExplainer",
    "SHAPResult",
    # Counterfactual
    "CounterfactualExplainer",
    "CounterfactualResult",
    # Feature importance aggregation
    "FeatureImportanceAggregator",
    "FeatureImportanceResult",
    # Decision logging
    "DecisionLogger",
    "StepRecord",
    "EpisodeSummary",
]
