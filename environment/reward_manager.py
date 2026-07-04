"""
RewardManager for XMARL-EV V2.

Purpose:
    Orchestrates the complete reward pipeline for a single charging-station
    agent at each timestep:

        Raw components → Normalise → (Optional clip) → Weight → Sum

    This is the ONLY module that computes the scalar reward the PPO agent
    receives.  It knows nothing about neural network internals and nothing
    about environment physics — it only handles the reward arithmetic.

Pipeline (addressing V1 failures):
    V1 failure: Raw numerical scales dominated.  V2G revenue (~£5 per session)
    dwarfed battery degradation (~£0.001 per step), making the degradation
    weight tuning futile.

    V2 fix:
        1. Each component is first normalised to ~N(0, 1) by RewardNormalizer.
        2. Optional per-component clip prevents extreme values dominating.
        3. Weights are then applied to the normalised values.
        4. The weighted sum is the final scalar reward.

    This means weights now represent genuine user preference, not a
    numerical hack to compensate for scale differences.

Output Contract:
    ``step()`` returns a ``RewardStep`` dataclass containing:
        - total_reward  : float (the scalar fed to PPO)
        - raw           : dict[str, float]    (before normalisation)
        - normalised    : dict[str, float]    (after normalisation, before weight)
        - weighted      : dict[str, float]    (after weighting)
        - contributions : dict[str, float]    (fraction of total absolute signal)

Design:
    - Owns a single ``RewardNormalizer``.
    - Disabled components contribute 0 to the total reward (and 0 to diagnostics).
    - The manager is stateless per-step — all state lives in ``RewardNormalizer``.
    - Evaluation mode (update_stats=False) uses frozen normaliser statistics.

Usage Example:
    from config.schemas import RewardConfig
    from environment.reward_manager import RewardManager, RawRewardComponents

    manager = RewardManager(RewardConfig())

    raw = RawRewardComponents(
        cost=-0.25,
        v2g=0.10,
        renewable=0.70,
        degradation=-4.5e-4,
        peak=-0.0,
        waiting=0.0,
        completion=0.0,
    )
    result = manager.step(raw)
    print(result.total_reward)         # scalar fed to PPO
    print(result.contributions)        # fraction each component contributed
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from config.schemas import RewardConfig
from environment.reward_normalizer import RewardNormalizer, COMPONENT_NAMES

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input / Output Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class RawRewardComponents:
    """Raw (un-normalised) values for all seven reward components.

    Purpose:
        Typed container the environment fills before calling
        ``RewardManager.step()``.  Separates environment physics from
        reward arithmetic.

    Sign Convention:
        Positive = good for the agent (revenue, renewable use, completion).
        Negative = bad for the agent (cost, degradation, peak, waiting).

    Fields:
        cost        : Electricity purchase cost [currency per kWh × energy].
                      Raw value should be ≤ 0.
        v2g         : Vehicle-to-Grid revenue.  Raw value should be ≥ 0.
        renewable   : Fraction of available PV energy utilised [0, 1].
        degradation : Monetary cost of battery SOH loss.  Raw value ≤ 0.
        peak        : Penalty for exceeding peak demand threshold.  Raw ≤ 0.
        waiting     : Penalty per step of connected-but-idle EV.  Raw ≤ 0.
        completion  : Bonus when EV departs with SOC ≥ target.  Raw ≥ 0.
    """

    cost: float = 0.0
    v2g: float = 0.0
    renewable: float = 0.0
    degradation: float = 0.0
    peak: float = 0.0
    waiting: float = 0.0
    completion: float = 0.0

    def to_dict(self) -> dict[str, float]:
        """Return all components as an ordered dict matching COMPONENT_NAMES."""
        return {name: getattr(self, name) for name in COMPONENT_NAMES}


@dataclass
class RewardStep:
    """Full breakdown of one timestep's reward computation.

    Purpose:
        Returned by ``RewardManager.step()``.  Contains all intermediate
        values so that ``DiagnosticsLogger`` can record them without
        needing to re-run the pipeline.

    Fields:
        total_reward  : The scalar reward given to the PPO agent.
        raw           : Raw component values (before normalisation).
        normalised    : Normalised component values (after Welford, before weight).
        weighted      : Weighted component values (after weight multiplication).
        contributions : Each component's fraction of |total_reward|.
                        Fractions sum to 1.0 (approximately).
        any_disabled  : True if at least one component was disabled in config.
    """

    total_reward: float
    raw: dict[str, float] = field(default_factory=dict)
    normalised: dict[str, float] = field(default_factory=dict)
    weighted: dict[str, float] = field(default_factory=dict)
    contributions: dict[str, float] = field(default_factory=dict)
    any_disabled: bool = False


# ---------------------------------------------------------------------------
# RewardManager
# ---------------------------------------------------------------------------


class RewardManager:
    """Orchestrates the full reward pipeline: raw → normalise → weight → sum.

    Purpose:
        Single entry point for all reward computation.  The environment calls
        ``step()`` once per timestep and receives a ``RewardStep`` containing
        the scalar total reward and all intermediate breakdowns.

    Inputs:
        config: ``RewardConfig`` — weights, enabled flags, normaliser settings.

    Outputs:
        Per ``step()`` call: ``RewardStep`` with all breakdowns.

    Responsibilities:
        - Delegate normalisation to ``RewardNormalizer``.
        - Apply component weights.
        - Compute contribution fractions.
        - Handle disabled components (contribute zero).
        - Support evaluation mode (frozen normaliser statistics).

    NOT responsible for:
        - Computing raw reward values (that is the environment's job).
        - Logging diagnostics (that is ``DiagnosticsLogger``'s job).
        - Neural network or PPO internals.

    Usage Example:
        manager = RewardManager(reward_config)
        raw = RawRewardComponents(cost=-0.25, degradation=-4.5e-4, ...)
        step = manager.step(raw)
        agent.learn(step.total_reward)
    """

    def __init__(self, config: RewardConfig) -> None:
        self._config = config
        self._normalizer = RewardNormalizer(config)
        logger.debug("RewardManager initialised.")

    # ------------------------------------------------------------------ #
    # Core API                                                             #
    # ------------------------------------------------------------------ #

    def step(
        self,
        raw: RawRewardComponents,
        update_stats: bool = True,
    ) -> RewardStep:
        """Process one timestep's raw reward components.

        Args:
            raw: ``RawRewardComponents`` from the environment.
            update_stats: If True (training), update normaliser running stats.
                          If False (evaluation), use frozen stats.

        Returns:
            ``RewardStep`` with total_reward and all intermediate breakdowns.
        """
        raw_dict = raw.to_dict()
        normalised: dict[str, float] = {}
        weighted: dict[str, float] = {}
        any_disabled = False

        for name in COMPONENT_NAMES:
            component_cfg = getattr(self._config, name)
            raw_val = raw_dict[name]

            if not component_cfg.enabled:
                # Disabled — zero contribution, no stats update
                normalised[name] = 0.0
                weighted[name] = 0.0
                any_disabled = True
                logger.debug("Component '%s' is disabled, contributing 0.", name)
                continue

            # Normalise
            if update_stats:
                normed = self._normalizer.update_and_normalize(name, raw_val)
            else:
                normed = self._normalizer.normalize_only(name, raw_val)

            normalised[name] = normed
            weighted[name] = normed * component_cfg.weight

        total_reward = sum(weighted.values())
        contributions = self._compute_contributions(weighted)

        logger.debug(
            "RewardManager.step: total=%.4f, components=%s",
            total_reward,
            {k: f"{v:.3f}" for k, v in weighted.items()},
        )

        return RewardStep(
            total_reward=total_reward,
            raw=raw_dict,
            normalised=normalised,
            weighted=weighted,
            contributions=contributions,
            any_disabled=any_disabled,
        )

    # ------------------------------------------------------------------ #
    # Normaliser access                                                    #
    # ------------------------------------------------------------------ #

    @property
    def normalizer(self) -> RewardNormalizer:
        """Direct access to the underlying ``RewardNormalizer``.

        Exposed for checkpointing and diagnostics; avoid mutating in tests.
        """
        return self._normalizer

    def state_dict(self) -> dict:
        """Serialise the manager state (normaliser statistics) for checkpointing."""
        return {"normalizer": self._normalizer.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        """Restore the manager state from a checkpoint.

        Args:
            state: Dict produced by ``state_dict()``.
        """
        self._normalizer.load_state_dict(state["normalizer"])

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _compute_contributions(
        weighted: dict[str, float],
    ) -> dict[str, float]:
        """Compute each component's fraction of the total absolute signal.

        If total absolute signal is 0 (all components are 0), all fractions
        are 0 to avoid division by zero.

        Args:
            weighted: Dict of weighted (post-normalisation) component values.

        Returns:
            Dict mapping component name → fraction in [0, 1].
        """
        total_abs = sum(abs(v) for v in weighted.values())
        if total_abs < 1e-12:
            return {name: 0.0 for name in weighted}
        return {name: abs(v) / total_abs for name, v in weighted.items()}

    def __repr__(self) -> str:
        enabled = [
            n for n in COMPONENT_NAMES if getattr(self._config, n).enabled
        ]
        weights = {
            n: getattr(self._config, n).weight for n in enabled
        }
        return (
            f"RewardManager(enabled={enabled}, weights={weights})"
        )
