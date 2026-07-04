"""
Battery Degradation Engine for XMARL-EV V2.

Purpose:
    Implements the NASA ARC capacity-fade physics model for EV battery
    degradation.  Called by the environment at every timestep to update
    battery state, compute degradation cost signals, and determine if
    the battery has reached end-of-life.

    This is the ONLY module allowed to modify battery SOH.

Physics Model (NASA ARC, DO NOT modify coefficients without re-fitting):
    Q(k) = Q_nominal × (1 - alpha × k^beta)
    where:
        k     = equivalent full cycle count (float, supports partial cycles)
        alpha = 0.0038  (fitted from B0005–B0018 discharge capacity data)
        beta  = 0.73    (fitted from B0005–B0018 discharge capacity data)

    SOH = Q(k) / Q_nominal = 1 - alpha × k^beta

Partial Cycle Handling (Half-Cycle Counting):
    The NASA model uses integer cycle counts.  The environment, however,
    executes at 15-minute timesteps with varying charge/discharge depths.
    This engine uses an ENERGY-THROUGHPUT approach to accumulate equivalent
    full cycles:

        Δ_equiv_cycles += |energy_kwh| / (2 × Q_nominal_kwh)

    Dividing by 2 × Q_nominal_kwh converts one-directional throughput to
    full-cycle equivalents (charging AND discharging together = 1 cycle).

Degradation Cost Conversion:
    Monetary cost of SOH loss per timestep:
        cost = ΔSOH × Q_nominal_kwh × replacement_cost_usd_per_kwh

Observation Features (6 degradation-specific, critical for SHAP):
    1. soh                  — current state of health [0..1]
    2. soh_loss_episode     — total SOH lost since episode start [0..1]
    3. equiv_cycles         — equivalent full cycles completed [float]
    4. degradation_rate     — ΔSOH / Δcycle at current point [float]
    5. eol_proximity        — (soh - eol_threshold) / (1 - eol_threshold)
    6. cycle_fraction       — equiv_cycles / max_cycles [0..1]

Design Rationale:
    - The engine is STATEFUL: it tracks cumulative cycles across an episode.
    - ``reset()`` restores state to episode-start configuration.
    - The engine never modifies the BatteryConfig it receives.
    - All public methods are pure-math (no I/O, no logging side effects).
    - Logging is at DEBUG level only so it never pollutes training output.

Usage Example:
    from config.schemas import BatteryConfig
    from environment.battery_degradation import BatteryDegradationEngine

    cfg = BatteryConfig(alpha=0.0038, beta=0.73, nominal_capacity_ah=2.0)
    engine = BatteryDegradationEngine(cfg, timestep_hours=0.25)

    engine.reset()
    for _ in range(96):  # one day of 15-min steps
        result = engine.step(energy_kwh=1.5, is_charging=False)
        print(result.soh, result.degradation_cost_usd)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

from config.schemas import BatteryConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step Result and Battery State Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DegradationStepResult:
    """Output produced by ``BatteryDegradationEngine.step()``.

    Purpose:
        Bundles all scalar outputs from a single degradation step so the
        environment can unpack exactly what it needs without multiple method
        calls.

    Fields:
        soh              : float — SOH after this step [0..1]
        delta_soh        : float — SOH lost this step (always ≥ 0)
        degradation_cost_usd : float — monetary cost of SOH loss this step [USD]
        equiv_cycles     : float — cumulative equivalent full cycles
        is_end_of_life   : bool  — True if SOH < eol_soh_threshold
        features         : dict  — 6 degradation observation features
    """

    soh: float
    delta_soh: float
    degradation_cost_usd: float
    equiv_cycles: float
    is_end_of_life: bool
    features: dict[str, float]


@dataclass
class BatteryState:
    """Complete internal state of the BatteryDegradationEngine.

    Purpose:
        Encapsulates all mutable state so that state_dict() / load_state_dict()
        can fully serialise and restore the engine (needed for checkpointing).

    Fields:
        soh              : Current SOH [0..1]
        equiv_cycles     : Cumulative equivalent full cycles since engine creation
        soh_at_episode_start : SOH when the current episode began
        cycles_at_episode_start : equiv_cycles when current episode began
        episode_energy_kwh : Total absolute energy throughput this episode [kWh]
    """

    soh: float
    equiv_cycles: float
    soh_at_episode_start: float
    cycles_at_episode_start: float
    episode_energy_kwh: float = 0.0


# ---------------------------------------------------------------------------
# Battery Degradation Engine
# ---------------------------------------------------------------------------


class BatteryDegradationEngine:
    """Computes EV battery SOH evolution using the NASA ARC capacity-fade model.

    Purpose:
        Maintains battery state across a training episode and provides
        per-timestep degradation cost signals and observation features.

    Inputs:
        config: ``BatteryConfig`` with NASA model coefficients and economic params.
        timestep_hours: Duration of each simulation step in hours (default 0.25 = 15 min).
        initial_equiv_cycles: Starting cycle count for a used battery.  0 = new battery.

    Outputs (per ``step()`` call):
        ``DegradationStepResult`` with SOH, cost, and observation features.

    Responsibilities:
        - Maintain equiv_cycles (float) accumulator
        - Apply NASA Q(k) = Q_nominal × (1 - alpha × k^beta) to get current SOH
        - Compute monetary degradation cost = ΔSOH × capacity_kwh × replacement_cost
        - Provide the 6 degradation observation features
        - Detect end-of-life

    NOT responsible for:
        - Deciding charging/discharging power levels (that is the agent's job)
        - Modifying any other environment state
        - Logging at INFO level during training

    Usage Example:
        engine = BatteryDegradationEngine(BatteryConfig(), timestep_hours=0.25)
        engine.reset()
        result = engine.step(energy_kwh=1.5, is_charging=False)
    """

    def __init__(
        self,
        config: BatteryConfig,
        timestep_hours: float = 0.25,
        initial_equiv_cycles: float = 0.0,
    ) -> None:
        if timestep_hours <= 0:
            raise ValueError(
                f"timestep_hours must be positive, got {timestep_hours}"
            )
        if initial_equiv_cycles < 0:
            raise ValueError(
                f"initial_equiv_cycles must be non-negative, "
                f"got {initial_equiv_cycles}"
            )

        self.config: BatteryConfig = config
        self.timestep_hours: float = timestep_hours

        # Derived physical quantities
        self.nominal_capacity_kwh: float = (
            config.nominal_capacity_ah * config.nominal_voltage / 1000.0
        )

        # Initialise state
        initial_soh = self._nasa_soh(initial_equiv_cycles)
        self._state = BatteryState(
            soh=initial_soh,
            equiv_cycles=initial_equiv_cycles,
            soh_at_episode_start=initial_soh,
            cycles_at_episode_start=initial_equiv_cycles,
        )

        logger.debug(
            "BatteryDegradationEngine initialised: "
            "alpha=%.4f, beta=%.3f, nominal_cap=%.4f kWh, "
            "initial_soh=%.4f, initial_cycles=%.2f",
            config.alpha,
            config.beta,
            self.nominal_capacity_kwh,
            initial_soh,
            initial_equiv_cycles,
        )

    # ------------------------------------------------------------------ #
    # Episode Management                                                   #
    # ------------------------------------------------------------------ #

    def reset(self, new_initial_cycles: float | None = None) -> None:
        """Reset engine to the start of a new episode.

        The battery's LIFETIME degradation (equiv_cycles) persists across
        episodes to model long-term wear.  Only episode-level accumulators
        (soh_at_episode_start, episode_energy_kwh) are reset.

        Args:
            new_initial_cycles: If provided, override the cumulative cycle count
                (used when resuming from a checkpoint at a specific wear level).
        """
        if new_initial_cycles is not None:
            if new_initial_cycles < 0:
                raise ValueError(
                    f"new_initial_cycles must be non-negative, "
                    f"got {new_initial_cycles}"
                )
            self._state.equiv_cycles = new_initial_cycles

        self._state.soh = self._nasa_soh(self._state.equiv_cycles)
        self._state.soh_at_episode_start = self._state.soh
        self._state.cycles_at_episode_start = self._state.equiv_cycles
        self._state.episode_energy_kwh = 0.0

        logger.debug(
            "BatteryDegradationEngine reset: soh=%.4f, cycles=%.2f",
            self._state.soh,
            self._state.equiv_cycles,
        )

    # ------------------------------------------------------------------ #
    # Core Step                                                            #
    # ------------------------------------------------------------------ #

    def step(
        self,
        energy_kwh: float,
        is_charging: bool,
    ) -> DegradationStepResult:
        """Process one simulation timestep of energy throughput.

        Computes the equivalent cycle increment from the energy processed,
        updates cumulative cycles, recomputes SOH via the NASA model, and
        returns full step metrics.

        Args:
            energy_kwh: Absolute energy [kWh] processed at this timestep.
                        Must be ≥ 0.  Sign is encoded by is_charging.
            is_charging: True if the battery is being charged (SOC increasing),
                         False if discharging (V2G or driving).

        Returns:
            ``DegradationStepResult`` with updated state and monetary cost.

        Notes:
            - Only DISCHARGING contributes to degradation in the half-cycle model
              (each charge+discharge pair = 1 cycle).  The divisor is
              Q_nominal_kwh (not 2× Q_nominal_kwh) when counting one direction.
            - Practically: Δcycles = |energy_kwh| / Q_nominal_kwh × 0.5
              ensures charging + discharging the full pack = exactly 1 cycle.
        """
        if energy_kwh < 0:
            energy_kwh = abs(energy_kwh)  # defensive: accept signed inputs

        # --- Compute equivalent cycle increment ---------------------------
        # Energy throughput half-cycle counting:
        # One full cycle = charging Q_nominal_kwh + discharging Q_nominal_kwh.
        # Each direction contributes 0.5 cycles.
        delta_cycles = self._energy_to_equiv_cycles(energy_kwh)

        # Capture SOH before update for delta computation
        soh_before = self._state.soh

        # --- Update cumulative state ---------------------------------------
        self._state.equiv_cycles += delta_cycles
        self._state.episode_energy_kwh += energy_kwh

        # --- Recompute SOH from NASA model --------------------------------
        new_soh = self._nasa_soh(self._state.equiv_cycles)
        # SOH cannot increase (clamp to previous value if numerical noise)
        self._state.soh = min(new_soh, soh_before)

        # --- Compute delta SOH and monetary cost --------------------------
        delta_soh = max(0.0, soh_before - self._state.soh)
        cost_usd = self._soh_to_cost(delta_soh)

        # --- Build observation features -----------------------------------
        features = self._compute_features()

        # --- End-of-life check -------------------------------------------
        is_eol = self._state.soh < self.config.eol_soh_threshold

        if is_eol:
            logger.debug(
                "Battery reached EOL: soh=%.4f < threshold=%.2f",
                self._state.soh,
                self.config.eol_soh_threshold,
            )

        result = DegradationStepResult(
            soh=self._state.soh,
            delta_soh=delta_soh,
            degradation_cost_usd=cost_usd,
            equiv_cycles=self._state.equiv_cycles,
            is_end_of_life=is_eol,
            features=features,
        )
        return result

    # ------------------------------------------------------------------ #
    # Direct SOH Queries                                                   #
    # ------------------------------------------------------------------ #

    def compute_soh_at_cycle(self, k: float) -> float:
        """Compute SOH at an arbitrary cycle count k using the NASA model.

        This is a PURE FUNCTION — it does NOT mutate internal state.
        Useful for fitting, validation, and plotting the capacity-fade curve.

        Args:
            k: Equivalent full cycle count (float ≥ 0).

        Returns:
            SOH ∈ [0, 1] at cycle k.
        """
        if k < 0:
            raise ValueError(f"Cycle count k must be non-negative, got {k}")
        return self._nasa_soh(k)

    def get_soh_curve(self, n_cycles: int) -> tuple[list[float], list[float]]:
        """Generate the full NASA capacity-fade curve from 0 to n_cycles.

        Pure function — does NOT mutate state.  Used for diagnostic plots.

        Args:
            n_cycles: Maximum cycle count for the curve (x-axis).

        Returns:
            (cycles, soh_values) — both lists of length n_cycles + 1.
        """
        cycles = list(range(n_cycles + 1))
        soh_values = [self._nasa_soh(k) for k in cycles]
        return cycles, soh_values

    # ------------------------------------------------------------------ #
    # Observation Feature Extraction                                       #
    # ------------------------------------------------------------------ #

    def get_degradation_features(self) -> dict[str, float]:
        """Return the 6 degradation-specific observation features.

        These are the features most important to SHAP explanations of the
        agent's V2G and charging decisions.

        Returns:
            Dict with keys matching the 6 feature names in the module docstring.
        """
        return self._compute_features()

    # ------------------------------------------------------------------ #
    # State Properties                                                     #
    # ------------------------------------------------------------------ #

    @property
    def soh(self) -> float:
        """Current state of health [0..1]."""
        return self._state.soh

    @property
    def equiv_cycles(self) -> float:
        """Cumulative equivalent full cycles since engine creation."""
        return self._state.equiv_cycles

    @property
    def soh_loss_episode(self) -> float:
        """Total SOH lost since the last ``reset()`` call."""
        return max(0.0, self._state.soh_at_episode_start - self._state.soh)

    @property
    def is_end_of_life(self) -> bool:
        """True if current SOH is below the EOL threshold."""
        return self._state.soh < self.config.eol_soh_threshold

    @property
    def remaining_useful_life_cycles(self) -> float:
        """Estimated remaining cycles until EOL (may be 0 if already at EOL).

        Computed by solving NASA model for k where SOH = eol_threshold:
            eol_threshold = 1 - alpha × k_eol^beta
            k_eol = ((1 - eol_threshold) / alpha)^(1/beta)
        """
        threshold = self.config.eol_soh_threshold
        alpha = self.config.alpha
        beta = self.config.beta
        if alpha <= 0 or beta <= 0:
            return 0.0
        try:
            k_eol = ((1.0 - threshold) / alpha) ** (1.0 / beta)
        except (ValueError, ZeroDivisionError):
            return 0.0
        return max(0.0, k_eol - self._state.equiv_cycles)

    # ------------------------------------------------------------------ #
    # Serialisation                                                        #
    # ------------------------------------------------------------------ #

    def state_dict(self) -> dict[str, float]:
        """Return a serialisable dict of all mutable state.

        Used by ``Checkpointer`` to persist engine state across runs.

        Returns:
            Dict with all float fields of ``BatteryState``.
        """
        return {
            "soh": self._state.soh,
            "equiv_cycles": self._state.equiv_cycles,
            "soh_at_episode_start": self._state.soh_at_episode_start,
            "cycles_at_episode_start": self._state.cycles_at_episode_start,
            "episode_energy_kwh": self._state.episode_energy_kwh,
        }

    def load_state_dict(self, state: dict[str, float]) -> None:
        """Restore engine state from a previously saved state dict.

        Args:
            state: Dict produced by ``state_dict()``.

        Raises:
            ValueError: If required keys are missing.
        """
        required = {
            "soh", "equiv_cycles", "soh_at_episode_start",
            "cycles_at_episode_start", "episode_energy_kwh",
        }
        missing = required - set(state.keys())
        if missing:
            raise ValueError(
                f"state_dict is missing keys: {missing}"
            )
        self._state = BatteryState(
            soh=float(state["soh"]),
            equiv_cycles=float(state["equiv_cycles"]),
            soh_at_episode_start=float(state["soh_at_episode_start"]),
            cycles_at_episode_start=float(state["cycles_at_episode_start"]),
            episode_energy_kwh=float(state["episode_energy_kwh"]),
        )
        logger.debug(
            "BatteryDegradationEngine state loaded: soh=%.4f, cycles=%.2f",
            self._state.soh,
            self._state.equiv_cycles,
        )

    # ------------------------------------------------------------------ #
    # Private Physics                                                      #
    # ------------------------------------------------------------------ #

    def _nasa_soh(self, k: float) -> float:
        """Compute SOH from the NASA ARC capacity-fade model.

        Formula:  SOH(k) = 1 - alpha × k^beta

        Clamped to [0, 1] to handle numerical edge cases.

        Args:
            k: Equivalent full cycles (float ≥ 0).

        Returns:
            SOH ∈ [0, 1].
        """
        if k <= 0.0:
            return float(self.config.initial_soh)
        soh = 1.0 - self.config.alpha * (k ** self.config.beta)
        return float(max(0.0, min(1.0, soh)))

    def _energy_to_equiv_cycles(self, energy_kwh: float) -> float:
        """Convert energy throughput [kWh] to equivalent full cycle fraction.

        Formula:  Δcycles = energy_kwh / (2 × Q_nominal_kwh)

        The factor of 2 comes from: 1 full cycle = 1 charge + 1 discharge.
        Each unidirectional energy throughput of Q_nominal_kwh = 0.5 cycles.

        Args:
            energy_kwh: Absolute energy processed this timestep [kWh].

        Returns:
            Equivalent cycle increment (float ≥ 0).
        """
        if self.nominal_capacity_kwh <= 0:
            return 0.0
        return energy_kwh / (2.0 * self.nominal_capacity_kwh)

    def _soh_to_cost(self, delta_soh: float) -> float:
        """Convert SOH loss to monetary degradation cost in USD.

        Formula:
            cost = delta_soh × Q_nominal_kwh × replacement_cost_usd_per_kwh

        Rationale:
            SOH loss of 1.0 → full battery lost → replacement cost applies.
            SOH loss of 0.01 → 1% of capacity lost → 1% of replacement cost.

        Args:
            delta_soh: SOH decrease this timestep (≥ 0).

        Returns:
            Cost in USD (≥ 0).
        """
        return (
            delta_soh
            * self.nominal_capacity_kwh
            * self.config.replacement_cost_usd_per_kwh
        )

    def _compute_features(self) -> dict[str, float]:
        """Compute the 6 degradation observation features.

        Returns:
            Dict mapping feature name to float value.  All values are on
            physically meaningful scales (not yet normalised — the
            ObservationBuilder handles normalisation in Phase 5).
        """
        soh = self._state.soh
        soh_loss_episode = self.soh_loss_episode
        equiv_cycles = self._state.equiv_cycles
        eol_threshold = self.config.eol_soh_threshold

        # Feature 5: EOL proximity — how far above EOL are we?
        # Range: [0, 1] where 0 = at EOL, 1 = brand new
        eol_range = 1.0 - eol_threshold
        eol_proximity = (
            (soh - eol_threshold) / eol_range
            if eol_range > 0
            else 0.0
        )
        eol_proximity = max(0.0, min(1.0, eol_proximity))

        # Feature 6: Cycle fraction — how worn is the battery relative to max cycles?
        cycle_fraction = min(1.0, equiv_cycles / max(1.0, self.config.max_cycles))

        # Feature 4: Instantaneous degradation rate = ΔSOH / Δcycle
        # Uses finite-difference approximation at current k
        # dSOH/dk = -alpha × beta × k^(beta-1)
        degradation_rate = self._nasa_degradation_rate(equiv_cycles)

        return {
            "soh": soh,
            "soh_loss_episode": soh_loss_episode,
            "equiv_cycles": equiv_cycles,
            "degradation_rate": degradation_rate,
            "eol_proximity": eol_proximity,
            "cycle_fraction": cycle_fraction,
        }

    def _nasa_degradation_rate(self, k: float) -> float:
        """Compute |dSOH/dk| at cycle k from the NASA model derivative.

        Formula: |dSOH/dk| = alpha × beta × k^(beta - 1)

        This is the MAGNITUDE of SOH loss per additional cycle.
        Larger values mean faster degradation.

        Args:
            k: Equivalent full cycles (float).

        Returns:
            Non-negative degradation rate [SOH/cycle].
        """
        if k <= 0.0:
            # At k=0, rate depends on k^(beta-1); for beta < 1, this → inf.
            # Return rate at k=0.01 to avoid singularity.
            k = 0.01
        try:
            rate = (
                self.config.alpha
                * self.config.beta
                * (k ** (self.config.beta - 1.0))
            )
            return float(max(0.0, rate))
        except (ValueError, OverflowError):
            return 0.0

    # ------------------------------------------------------------------ #
    # Magic                                                                #
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        return (
            f"BatteryDegradationEngine("
            f"soh={self._state.soh:.4f}, "
            f"cycles={self._state.equiv_cycles:.2f}, "
            f"alpha={self.config.alpha}, "
            f"beta={self.config.beta})"
        )
