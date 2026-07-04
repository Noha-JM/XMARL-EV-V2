"""
ObservationBuilder for XMARL-EV V2.

Purpose:
    Assembles and normalises the per-timestep observation vector that the PPO
    agent receives.  This is the ONLY module allowed to construct observations.

Design Principles (addressing V1 failures):
    - Domain-specific normalisation per feature, not ad-hoc scaling.
      Features with known physical bounds ([0,1] SOC, [0,1] SOH) are kept
      as-is; prices and powers are divided by configurable max values.
    - Running-statistics normalisation (Welford) is deliberately NOT used here.
      That technique is appropriate for reward components whose scale is unknown
      a priori.  Observation features have well-defined physical ranges; using
      online normalisation would introduce non-stationarity in the observation
      space, destabilising PPO.
    - Feature names are stored as a list in the same order as the returned
      vector, enabling zero-configuration SHAP attribution plots.
    - Feature groups can be toggled via ``ObservationConfig`` flags, enabling
      ablation studies without modifying source code.
    - The builder is STATELESS between episodes: it holds only config and
      derived scalars, not episode-level accumulators.

Observation Layout (with all features enabled):
    Index  Name                  Range        Normalisation
    -----  --------------------  -----------  -----------------------
    0      time_sin              [-1, 1]      sin(2π·t / steps_per_ep)
    1      time_cos              [-1, 1]      cos(2π·t / steps_per_ep)
       (or: 2 if use_time_encoding=False → raw time_frac [0,1])
    2      soc                   [0, 1]       identity (physics bound)
    3      required_soc          [0, 1]       identity
    4      soc_deficit           [0, 1]       (required_soc - soc).clip(0)
    5      remaining_time_frac   [0, 1]       steps_remaining / total_steps
    6      buy_price_norm        [0, 1]       price / max_buy_price
    7      sell_price_norm       [0, 1]       price / max_buy_price (same scale)
    8      charging_power_norm   [0, 1]       power / max_charge_power_kw
    9      discharging_power_norm[0, 1]       power / max_discharge_power_kw
    10     prev_action           [-1, 1]      raw normalised action (agent output)
    11     prev_reward           [-1, 1]      clipped to obs_clip_range
    ---  (if include_pv_features=True) ---
    12     pv_generation_frac    [0, 1]       pv_kw / pv_peak_kw
    ---  (if include_bess_features=True) ---
    13     bess_soc              [0, 1]       identity
    ---  (if include_degradation_features=True) ---
    14     soh                   [0, 1]       identity
    15     soh_deficit           [0, 1]       (1 - soh) / (1 - eol_threshold)
    16     soh_loss_episode      [0, 1]       identity (bounded by physics)
    17     degradation_rate      [0, +∞)      kept raw; clipped to obs_clip_range
    18     eol_proximity         [0, 1]       identity (from BatteryDegradationEngine)
    19     cycle_fraction        [0, 1]       identity

    Total (all enabled):    20 features
    Total (no degradation): 14 features
    Total (no PV, no BESS, no degradation): 12 features

Inputs:
    config: ``ObservationConfig`` with normalisation and ablation flags.
    env_config: ``EnvConfig`` for physical bounds (max power, peak PV, etc.).

Outputs:
    ``np.ndarray`` of shape ``(obs_dim,)`` — normalised, clipped observation.
    ``feature_names`` property — ``list[str]`` of length ``obs_dim`` for SHAP.

Usage Example:
    from config.schemas import EnvConfig, ObservationConfig
    from environment.observation_builder import ObservationBuilder, ObservationInput

    builder = ObservationBuilder(env_cfg.observation, env_cfg)

    obs_input = ObservationInput(
        timestep=5,
        soc=0.4,
        required_soc=0.8,
        remaining_steps=90,
        buy_price=0.28,
        sell_price=0.08,
        charging_power_kw=11.0,
        discharging_power_kw=0.0,
        prev_action=0.5,
        prev_reward=-0.1,
        pv_kw=15.0,
        bess_soc=0.6,
        degradation_features={
            'soh': 0.95, 'soh_loss_episode': 0.002,
            'equiv_cycles': 5.0, 'degradation_rate': 0.003,
            'eol_proximity': 0.75, 'cycle_fraction': 0.01,
        },
    )
    obs_vec = builder.build(obs_input)
    print(builder.feature_names)   # ['time_sin', 'time_cos', ...]
    print(obs_vec.shape)           # (20,)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config.schemas import EnvConfig, ObservationConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Input container — typed struct the environment fills each step
# ---------------------------------------------------------------------------


@dataclass
class ObservationInput:
    """Typed container for all raw inputs needed to build one observation.

    Purpose:
        Decouples the environment from the internal ordering / normalisation
        logic inside ``ObservationBuilder``.  The environment fills this
        struct; the builder reads it.

    Fields:
        timestep        : int  — current step index within the episode [0, T)
        soc             : float — current EV state of charge [0, 1]
        required_soc    : float — target SOC at departure [0, 1]
        remaining_steps : int  — steps until departure (0 = EV just departed)
        buy_price       : float — current electricity buy price [currency/kWh]
        sell_price      : float — current V2G sell price [currency/kWh]
        charging_power_kw   : float — actual charging power this step [kW] (≥ 0)
        discharging_power_kw: float — actual V2G power this step [kW] (≥ 0)
        prev_action     : float — previous agent action (normalised, [-1, 1])
        prev_reward     : float — previous total reward (raw scalar)
        pv_kw           : float — PV generation this step [kW] (≥ 0)
        bess_soc        : float — BESS state of charge [0, 1]
        degradation_features : dict — output of BatteryDegradationEngine.get_degradation_features()
            Expected keys: 'soh', 'soh_loss_episode', 'equiv_cycles',
                           'degradation_rate', 'eol_proximity', 'cycle_fraction'
        ev_connected    : bool — whether an EV is currently connected
    """

    timestep: int
    soc: float
    required_soc: float
    remaining_steps: int
    buy_price: float
    sell_price: float
    charging_power_kw: float
    discharging_power_kw: float
    prev_action: float
    prev_reward: float
    pv_kw: float = 0.0
    bess_soc: float = 0.5
    degradation_features: dict[str, float] = field(default_factory=dict)
    ev_connected: bool = True


# ---------------------------------------------------------------------------
# ObservationBuilder
# ---------------------------------------------------------------------------


class ObservationBuilder:
    """Assembles and normalises the per-timestep observation vector.

    Purpose:
        Single responsibility: convert raw environment state into a
        normalised, clipped numpy array suitable for a neural network.

    Inputs:
        obs_config: ``ObservationConfig`` — feature toggles and clip range.
        env_config: ``EnvConfig`` — physical bounds (max power, PV peak, etc.).

    Outputs:
        Per ``build()`` call: ``np.ndarray`` of shape ``(obs_dim,)``

    Design Rationale:
        - All normalisation uses STATIC domain knowledge (physical bounds),
          not running statistics.  This keeps the observation space stationary,
          which is a requirement for stable PPO training.
        - Sinusoidal time encoding (sin + cos) preserves temporal periodicity.
          A raw hour fraction would make t=0 and t=23h look equidistant from
          noon, but sin/cos encoding makes t=0 and t=24h identical (correct).
        - The builder is constructed once and reused across all episodes.
          It contains NO episode-level state.

    Usage Example:
        builder = ObservationBuilder(env_cfg.observation, env_cfg)
        obs = builder.build(obs_input)
        names = builder.feature_names   # for SHAP plots
    """

    # Degradation feature keys expected from BatteryDegradationEngine
    _DEGRADATION_KEYS: tuple[str, ...] = (
        "soh",
        "soh_loss_episode",
        "equiv_cycles",
        "degradation_rate",
        "eol_proximity",
        "cycle_fraction",
    )

    def __init__(
        self,
        obs_config: ObservationConfig,
        env_config: EnvConfig,
    ) -> None:
        self._obs_cfg: ObservationConfig = obs_config
        self._env_cfg: EnvConfig = env_config

        # Derived normalisation constants — computed once at construction
        self._steps_per_episode: int = (
            env_config.charging_station.steps_per_episode
        )
        self._max_charge_kw: float = (
            env_config.charging_station.max_charge_power_kw
        )
        self._max_discharge_kw: float = (
            env_config.charging_station.max_discharge_power_kw
        )
        self._pv_peak_kw: float = max(env_config.pv_peak_kw, 1e-8)  # avoid /0
        self._eol_threshold: float = env_config.battery.eol_soh_threshold
        self._max_cycles: float = float(max(env_config.battery.max_cycles, 1))
        self._clip: float = obs_config.obs_clip_range

        # Max buy price used to normalise both buy and sell prices.
        # A hardcoded 2.0 $/kWh is a conservative upper bound that covers
        # even extreme peak tariffs.  Prices above this will be clipped.
        self._max_price: float = 2.0

        # Build and cache the feature name list (order matches _assemble())
        self._feature_names: list[str] = self._build_feature_names()

        logger.debug(
            "ObservationBuilder initialised: obs_dim=%d, clip=%.1f, "
            "time_encoding=%s, pv=%s, bess=%s, degradation=%s",
            self.obs_dim,
            self._clip,
            obs_config.use_time_encoding,
            obs_config.include_pv_features,
            obs_config.include_bess_features,
            obs_config.include_degradation_features,
        )

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    @property
    def obs_dim(self) -> int:
        """Dimension of the observation vector (depends on config flags).

        Use this to define the gym observation space.
        """
        return len(self._feature_names)

    @property
    def feature_names(self) -> list[str]:
        """Ordered list of feature names matching the observation vector.

        Returns a COPY so callers cannot mutate the internal list.
        Used by SHAP, logging, and diagnostic plots.
        """
        return list(self._feature_names)

    def build(self, obs_input: ObservationInput) -> np.ndarray:
        """Build a normalised observation vector from raw environment state.

        Args:
            obs_input: ``ObservationInput`` populated by the environment.

        Returns:
            ``np.ndarray`` of shape ``(obs_dim,)`` with dtype float32.
            All values are clipped to ``[-obs_clip_range, +obs_clip_range]``.

        Raises:
            ValueError: If required degradation feature keys are missing and
                ``include_degradation_features=True``.
        """
        features = self._assemble(obs_input)

        # Final global clip — defence against any unexpected outlier
        obs = np.clip(
            np.array(features, dtype=np.float32),
            -self._clip,
            self._clip,
        )

        if obs.shape[0] != self.obs_dim:
            raise RuntimeError(
                f"Built observation has shape {obs.shape} but expected "
                f"({self.obs_dim},).  This is a bug in ObservationBuilder."
            )

        logger.debug(
            "Observation built: dim=%d, min=%.3f, max=%.3f",
            obs.shape[0],
            float(obs.min()),
            float(obs.max()),
        )
        return obs

    def build_zero(self) -> np.ndarray:
        """Return a zero observation vector of the correct shape and dtype.

        Used at episode start before the first real observation is available.
        """
        return np.zeros(self.obs_dim, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Feature Assembly — one method per group (Single Responsibility)      #
    # ------------------------------------------------------------------ #

    def _assemble(self, inp: ObservationInput) -> list[float]:
        """Concatenate all enabled feature groups in canonical order.

        The order here MUST match ``_build_feature_names()``.
        """
        feats: list[float] = []

        # Group 1: Time features
        feats.extend(self._time_features(inp.timestep))

        # Group 2: EV state features (always included)
        feats.extend(self._ev_state_features(inp))

        # Group 3: Price features (always included)
        feats.extend(self._price_features(inp))

        # Group 4: Power features (always included)
        feats.extend(self._power_features(inp))

        # Group 5: PV generation (optional)
        if self._obs_cfg.include_pv_features:
            feats.extend(self._pv_features(inp))

        # Group 6: BESS (optional)
        if self._obs_cfg.include_bess_features:
            feats.extend(self._bess_features(inp))

        # Group 7: Battery degradation (optional — critical for SHAP)
        if self._obs_cfg.include_degradation_features:
            feats.extend(self._degradation_features(inp))

        return feats

    def _time_features(self, timestep: int) -> list[float]:
        """Encode current time as sinusoidal features or raw fraction.

        Sinusoidal encoding: phase = 2π × t / T
            sin(phase) and cos(phase) form a 2D point on the unit circle.
            This makes t=0 and t=T−1 adjacent, correctly modelling the
            periodic nature of daily scheduling.

        Args:
            timestep: Current step index within the episode [0, T).

        Returns:
            List of 2 floats (sin/cos) or 1 float (raw fraction).
        """
        t = float(timestep)
        T = float(max(self._steps_per_episode, 1))

        if self._obs_cfg.use_time_encoding:
            phase = 2.0 * math.pi * t / T
            return [math.sin(phase), math.cos(phase)]
        else:
            return [t / T]  # raw fraction ∈ [0, 1)

    def _ev_state_features(self, inp: ObservationInput) -> list[float]:
        """EV battery and session state features.

        Returns:
            [soc, required_soc, soc_deficit, remaining_time_frac, prev_action, prev_reward]
        """
        soc = float(np.clip(inp.soc, 0.0, 1.0))
        required_soc = float(np.clip(inp.required_soc, 0.0, 1.0))
        soc_deficit = float(np.clip(required_soc - soc, 0.0, 1.0))
        remaining_time_frac = float(inp.remaining_steps) / float(
            max(self._steps_per_episode, 1)
        )
        remaining_time_frac = float(np.clip(remaining_time_frac, 0.0, 1.0))
        prev_action = float(np.clip(inp.prev_action, -1.0, 1.0))
        prev_reward = float(inp.prev_reward)  # clipped later by global clip

        return [
            soc,
            required_soc,
            soc_deficit,
            remaining_time_frac,
            prev_action,
            prev_reward,
        ]

    def _price_features(self, inp: ObservationInput) -> list[float]:
        """Electricity price features normalised to [0, 1].

        Both buy and sell are divided by ``_max_price`` so they share the
        same scale and the sell-to-buy ratio is preserved in feature space.

        Returns:
            [buy_price_norm, sell_price_norm]
        """
        buy = float(np.clip(inp.buy_price / self._max_price, 0.0, 1.0))
        sell = float(np.clip(inp.sell_price / self._max_price, 0.0, 1.0))
        return [buy, sell]

    def _power_features(self, inp: ObservationInput) -> list[float]:
        """Charging and discharging power normalised by station max.

        Returns:
            [charging_power_norm, discharging_power_norm]
        """
        max_c = max(self._max_charge_kw, 1e-8)
        max_d = max(self._max_discharge_kw, 1e-8)
        charge = float(np.clip(inp.charging_power_kw / max_c, 0.0, 1.0))
        discharge = float(np.clip(inp.discharging_power_kw / max_d, 0.0, 1.0))
        return [charge, discharge]

    def _pv_features(self, inp: ObservationInput) -> list[float]:
        """PV solar generation as a fraction of installed peak capacity.

        Returns:
            [pv_generation_frac]  ∈ [0, 1]
        """
        frac = float(np.clip(inp.pv_kw / self._pv_peak_kw, 0.0, 1.0))
        return [frac]

    def _bess_features(self, inp: ObservationInput) -> list[float]:
        """Stationary BESS state of charge.

        Returns:
            [bess_soc]  ∈ [0, 1]
        """
        bess = float(np.clip(inp.bess_soc, 0.0, 1.0))
        return [bess]

    def _degradation_features(self, inp: ObservationInput) -> list[float]:
        """Six battery degradation features critical for SHAP attribution.

        Expected keys in ``inp.degradation_features``:
            'soh'             — current state of health [0, 1]
            'soh_loss_episode'— SOH lost since episode start [0, 1]
            'equiv_cycles'    — equivalent full cycles (raw, clamped/normalised)
            'degradation_rate'— |dSOH/dk| at current cycle count
            'eol_proximity'   — (soh − eol_threshold) / (1 − eol_threshold)
            'cycle_fraction'  — equiv_cycles / max_cycles

        Returns:
            List of 6 floats, each normalised to an interpretable scale.

        Raises:
            ValueError: If any required key is missing and the feature group
                is enabled.
        """
        df = inp.degradation_features
        missing = [k for k in self._DEGRADATION_KEYS if k not in df]
        if missing:
            raise ValueError(
                f"ObservationBuilder: degradation_features dict is missing "
                f"required keys: {missing}.  Ensure BatteryDegradationEngine."
                f"get_degradation_features() is called before building obs."
            )

        soh = float(np.clip(df["soh"], 0.0, 1.0))

        # soh_deficit: how far below 1.0 the battery has fallen, normalised by
        # the usable degradation headroom (from new to EOL)
        eol_range = max(1.0 - self._eol_threshold, 1e-8)
        soh_deficit = float(np.clip((1.0 - soh) / eol_range, 0.0, 1.0))

        soh_loss_ep = float(np.clip(df["soh_loss_episode"], 0.0, 1.0))

        # degradation_rate is unbounded in principle — let the global clip
        # handle outliers; do not normalise by an arbitrary constant here
        degradation_rate = float(max(0.0, df["degradation_rate"]))

        eol_proximity = float(np.clip(df["eol_proximity"], 0.0, 1.0))
        cycle_fraction = float(np.clip(df["cycle_fraction"], 0.0, 1.0))

        return [
            soh,
            soh_deficit,
            soh_loss_ep,
            degradation_rate,
            eol_proximity,
            cycle_fraction,
        ]

    # ------------------------------------------------------------------ #
    # Feature Name Construction                                            #
    # ------------------------------------------------------------------ #

    def _build_feature_names(self) -> list[str]:
        """Build the ordered list of feature names matching ``_assemble()``.

        Called once at construction.  The returned list is cached in
        ``_feature_names`` and exposed via the ``feature_names`` property.

        Returns:
            list of str, one entry per observation dimension.
        """
        names: list[str] = []

        # Group 1: Time
        if self._obs_cfg.use_time_encoding:
            names += ["time_sin", "time_cos"]
        else:
            names += ["time_frac"]

        # Group 2: EV state
        names += [
            "soc",
            "required_soc",
            "soc_deficit",
            "remaining_time_frac",
            "prev_action",
            "prev_reward",
        ]

        # Group 3: Prices
        names += ["buy_price_norm", "sell_price_norm"]

        # Group 4: Powers
        names += ["charging_power_norm", "discharging_power_norm"]

        # Group 5: PV (optional)
        if self._obs_cfg.include_pv_features:
            names += ["pv_generation_frac"]

        # Group 6: BESS (optional)
        if self._obs_cfg.include_bess_features:
            names += ["bess_soc"]

        # Group 7: Degradation (optional)
        if self._obs_cfg.include_degradation_features:
            names += [
                "battery_soh",
                "battery_soh_deficit",
                "battery_soh_loss_episode",
                "battery_degradation_rate",
                "battery_eol_proximity",
                "battery_cycle_fraction",
            ]

        return names

    # ------------------------------------------------------------------ #
    # Diagnostics / introspection                                          #
    # ------------------------------------------------------------------ #

    def describe(self) -> str:
        """Return a human-readable summary of the observation layout.

        Useful for logging at experiment start and debugging.
        """
        lines = [
            f"ObservationBuilder — obs_dim={self.obs_dim}",
            f"  clip_range     : ±{self._clip}",
            f"  time_encoding  : {'sinusoidal (sin+cos)' if self._obs_cfg.use_time_encoding else 'raw fraction'}",
            f"  include_pv     : {self._obs_cfg.include_pv_features}",
            f"  include_bess   : {self._obs_cfg.include_bess_features}",
            f"  include_degr   : {self._obs_cfg.include_degradation_features}",
            "  Features:",
        ]
        for i, name in enumerate(self._feature_names):
            lines.append(f"    [{i:2d}] {name}")
        return "\n".join(lines)

    def get_feature_index(self, name: str) -> int:
        """Return the index of a named feature in the observation vector.

        Args:
            name: Feature name as returned by ``feature_names``.

        Returns:
            Integer index into the observation array.

        Raises:
            KeyError: If the name is not in the current feature set.
        """
        try:
            return self._feature_names.index(name)
        except ValueError:
            raise KeyError(
                f"Feature '{name}' not found in observation. "
                f"Available features: {self._feature_names}"
            )

    def __repr__(self) -> str:
        return (
            f"ObservationBuilder(obs_dim={self.obs_dim}, "
            f"clip={self._clip}, "
            f"time={'sin/cos' if self._obs_cfg.use_time_encoding else 'frac'}, "
            f"pv={self._obs_cfg.include_pv_features}, "
            f"bess={self._obs_cfg.include_bess_features}, "
            f"degradation={self._obs_cfg.include_degradation_features})"
        )
