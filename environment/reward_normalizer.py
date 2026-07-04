"""
RewardNormalizer for XMARL-EV V2.

Purpose:
    Applies per-component online normalisation to raw reward signals before
    they are weighted and summed.  This is the architectural fix for the V1
    failure where V2G revenue (£ scale) and battery degradation (1e-4 scale)
    had incompatible magnitudes that made weight tuning meaningless.

Core Principle:
    Each of the seven reward components (cost, v2g, renewable, degradation,
    peak, waiting, completion) has its own independent ``ScalarRunningMeanStd``
    estimator.  At every timestep:
        1. The raw component value updates the estimator.
        2. The normalised value (x - mean) / std is returned.
        3. An optional per-component clip is applied.

    After normalisation all components are approximately N(0, 1).
    The ``RewardManager`` then multiplies by weights — which now express
    genuine priority rather than compensating for numerical scale.

Warm-up Behaviour:
    During the first few timesteps, ``ScalarRunningMeanStd`` returns
    variance=1.0 (its warm-up default) when count < 2.  This means the raw
    value is returned without scaling until statistics stabilise.  This is
    intentional and safe — the global normaliser_clip in RewardConfig provides
    a hard bound during warm-up.

Design:
    - One ``ScalarRunningMeanStd`` per named component.
    - Component names are fixed to the seven keys in ``RewardConfig``.
    - Statistics persist across episodes (lifetime normaliser, not episode-level).
    - Full serialisation via state_dict / load_state_dict for checkpointing.
    - Independent of ``RewardManager`` — can be tested and profiled in isolation.

Usage Example:
    from config.schemas import RewardConfig
    from environment.reward_normalizer import RewardNormalizer

    normalizer = RewardNormalizer(RewardConfig())
    normalizer.update_and_normalize("degradation", raw_value=-0.00045)
    # → approximately (raw - running_mean) / running_std
"""

from __future__ import annotations

import logging
from typing import Any

from config.schemas import RewardConfig
from utils.running_stats import ScalarRunningMeanStd

logger = logging.getLogger(__name__)

# Canonical ordered list of all seven reward component names.
# This order is fixed and must match RewardConfig field order.
COMPONENT_NAMES: tuple[str, ...] = (
    "cost",
    "v2g",
    "renewable",
    "degradation",
    "peak",
    "waiting",
    "completion",
)


class RewardNormalizer:
    """Per-component online normaliser for reward signals.

    Purpose:
        Wraps seven independent ``ScalarRunningMeanStd`` estimators — one per
        reward component — and exposes a clean update + normalise interface.

    Inputs:
        config: ``RewardConfig`` — provides global normaliser_clip and
                per-component clip_after_norm values.

    Outputs:
        Per ``update_and_normalize()`` call: normalised float value, clipped
        to the component-specific or global clip range.

    Design Rationale:
        The normaliser is STATEFUL across the entire training run, not just
        per episode.  This is correct because:
        - We want statistics to reflect the long-run distribution of each
          component, not just the current episode.
        - Episode-level reset would throw away valuable scale information.
        - The running statistics are saved in checkpoints alongside model
          weights so training can resume seamlessly.

    Usage Example:
        norm = RewardNormalizer(reward_config)
        normed_cost = norm.update_and_normalize("cost", -0.25)
        normed_degr = norm.update_and_normalize("degradation", -4.5e-4)
        # Both are now on approximately the same scale.
    """

    def __init__(self, config: RewardConfig) -> None:
        self._config = config
        self._clip_global: float = config.normaliser_clip
        self._frozen: bool = False  # when True, normalize_only() is used by update_and_normalize()

        # Build one ScalarRunningMeanStd per component.
        # The clip_range passed here is the per-component clip_after_norm
        # (may be None → no component-level clip, rely on global).
        self._stats: dict[str, ScalarRunningMeanStd] = {}
        for name in COMPONENT_NAMES:
            component_cfg = getattr(config, name)
            per_component_clip = (
                component_cfg.clip_after_norm
                if component_cfg.clip_after_norm is not None
                else self._clip_global
            )
            self._stats[name] = ScalarRunningMeanStd(
                epsilon=1e-8,
                clip_range=per_component_clip,
            )

        logger.debug(
            "RewardNormalizer initialised with %d components, "
            "global_clip=%.1f",
            len(self._stats),
            self._clip_global,
        )

    # ------------------------------------------------------------------ #
    # Core API                                                             #
    # ------------------------------------------------------------------ #

    def update_and_normalize(self, component: str, raw_value: float) -> float:
        """Update running statistics and return the normalised value.

        When the normaliser is frozen (``freeze()`` was called), this method
        behaves identically to ``normalize_only()`` — statistics are NOT
        updated.  This is the correct behaviour for evaluation episodes.

        Workflow (unfrozen):
            1. Feed ``raw_value`` into the component's ``ScalarRunningMeanStd``.
            2. Return ``(raw_value - mean) / std``, clipped.

        Args:
            component: One of the seven component names in COMPONENT_NAMES.
            raw_value: The raw (un-normalised) reward component value.

        Returns:
            Normalised float, clipped to ``clip_after_norm`` or
            ``normaliser_clip`` (global fallback).

        Raises:
            KeyError: If component is not a recognised reward component name.
        """
        self._validate_component(component)
        estimator = self._stats[component]
        if not self._frozen:
            estimator.update(raw_value)
        normed = estimator.normalize(raw_value)
        logger.debug(
            "Reward component '%s': raw=%.6f → normed=%.4f "
            "(mean=%.4f, std=%.4f, frozen=%s)",
            component, raw_value, normed,
            estimator.mean, estimator.std, self._frozen,
        )
        return normed

    def normalize_only(self, component: str, raw_value: float) -> float:
        """Normalise WITHOUT updating running statistics.

        Use this for evaluation runs where you don't want to contaminate
        the training statistics with evaluation-episode data.

        Args:
            component: Reward component name.
            raw_value: Raw value to normalise.

        Returns:
            Normalised float using current (frozen) statistics.
        """
        self._validate_component(component)
        return self._stats[component].normalize(raw_value)

    # ------------------------------------------------------------------ #
    # Introspection                                                        #
    # ------------------------------------------------------------------ #

    def get_stats(self, component: str) -> dict[str, float]:
        """Return the current running statistics for a component.

        Args:
            component: Reward component name.

        Returns:
            Dict with keys: 'mean', 'std', 'variance', 'count'.
        """
        self._validate_component(component)
        est = self._stats[component]
        return {
            "mean": est.mean,
            "std": est.std,
            "variance": est.variance,
            "count": float(est.count),
        }

    def get_all_stats(self) -> dict[str, dict[str, float]]:
        """Return running statistics for all components.

        Returns:
            Dict mapping component name → stats dict.
        """
        return {name: self.get_stats(name) for name in COMPONENT_NAMES}

    @property
    def component_names(self) -> tuple[str, ...]:
        """Ordered tuple of component names."""
        return COMPONENT_NAMES

    # ------------------------------------------------------------------ #
    # Freeze / Unfreeze                                                    #
    # ------------------------------------------------------------------ #

    def freeze(self) -> None:
        """Freeze the normaliser: ``update_and_normalize()`` will no longer
        update running statistics — it behaves like ``normalize_only()``.

        Call this before evaluation episodes so that evaluation data does
        not contaminate the training-time statistics.

        Example:
            normalizer.freeze()
            # ... evaluation loop ...
            normalizer.unfreeze()  # resume training
        """
        self._frozen = True
        logger.debug("RewardNormalizer frozen — statistics will not be updated.")

    def unfreeze(self) -> None:
        """Unfreeze the normaliser: resume updating statistics on each call."""
        self._frozen = False
        logger.debug("RewardNormalizer unfrozen — statistics will be updated.")

    @property
    def is_frozen(self) -> bool:
        """Whether the normaliser is currently frozen."""
        return self._frozen

    # ------------------------------------------------------------------ #
    # Extended Diagnostics                                                 #
    # ------------------------------------------------------------------ #

    def get_extended_stats(self) -> dict[str, dict[str, float]]:
        """Return full extended statistics for all components.

        Includes mean, std, variance, count, raw_min, raw_max,
        raw_range, clip_hit_rate, and clip_range.

        Returns:
            Dict mapping component name → extended stats dict.
        """
        return {name: self._stats[name].get_extended_stats()
                for name in COMPONENT_NAMES}

    def reward_entropy(self) -> float:
        """Compute the entropy of the reward contribution distribution.

        Uses the mean contribution fractions (from normaliser stats) to
        compute Shannon entropy:
            H = -sum(p_i * log(p_i))
        where p_i is the normalised mean |weighted| contribution of
        component i.

        A higher entropy means contributions are more balanced across
        components (good).  A lower entropy means one component dominates
        (the V1 failure mode).

        Maximum entropy (all 7 components equal) = log(7) ≈ 1.946 nats.

        Returns:
            Shannon entropy in nats.  Returns 0.0 if insufficient data.
        """
        import math
        stds = [self._stats[n].std for n in COMPONENT_NAMES]
        total = sum(stds)
        if total < 1e-12:
            return 0.0
        probs = [s / total for s in stds]
        entropy = -sum(p * math.log(p + 1e-12) for p in probs)
        return float(entropy)

    # ------------------------------------------------------------------ #
    # Serialisation                                                        #
    # ------------------------------------------------------------------ #

    def state_dict(self) -> dict[str, Any]:
        """Serialise all running statistics for checkpointing.

        Returns:
            Nested dict: {component_name: ScalarRunningMeanStd.state_dict()}.
        """
        return {name: self._stats[name].state_dict() for name in COMPONENT_NAMES}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore running statistics from a checkpoint.

        Args:
            state: Dict produced by ``state_dict()``.

        Raises:
            ValueError: If any component name is missing from the state.
        """
        missing = [n for n in COMPONENT_NAMES if n not in state]
        if missing:
            raise ValueError(
                f"RewardNormalizer state_dict is missing components: {missing}"
            )
        for name in COMPONENT_NAMES:
            self._stats[name].load_state_dict(state[name])
        logger.debug("RewardNormalizer state loaded from checkpoint.")

    def reset_all(self) -> None:
        """Reset all running statistics to the initial (empty) state.

        WARNING: This discards all accumulated normalisation statistics.
        Only call at the very start of a fresh training run, NOT between
        episodes (statistics should persist across episodes).
        """
        for name in COMPONENT_NAMES:
            self._stats[name].reset()
        logger.warning(
            "RewardNormalizer: all statistics reset.  This should only "
            "happen at the start of a fresh training run."
        )

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _validate_component(self, component: str) -> None:
        if component not in self._stats:
            raise KeyError(
                f"Unknown reward component '{component}'. "
                f"Valid components: {list(COMPONENT_NAMES)}"
            )

    def __repr__(self) -> str:
        parts = [
            f"  {n}: count={self._stats[n].count}, "
            f"mean={self._stats[n].mean:.4f}, std={self._stats[n].std:.4f}"
            for n in COMPONENT_NAMES
        ]
        return "RewardNormalizer(\n" + "\n".join(parts) + "\n)"
