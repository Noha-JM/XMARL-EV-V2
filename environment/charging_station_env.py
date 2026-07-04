"""
ChargingStationEnvironment — XMARL-EV V2 Environment Orchestrator.

Purpose:
    The central simulation environment for Explainable Multi-Agent RL for
    Smart EV Charging with Battery Degradation.  It implements the
    gymnasium-compatible Env API and orchestrates all Phase 4–6 modules:

        BatteryDegradationEngine  → NASA capacity-fade physics per EV
        ObservationBuilder        → normalised state vector per station
        RewardManager             → normalise → weight → sum
        DiagnosticsLogger         → per-episode reward diagnostics
        TariffLoader              → buy/sell price profiles
        PVLoader                  → solar generation time-series
        EVScheduleLoader          → real EV session data (ACN Caltech)

Architecture Principles:
    1. Single Responsibility: This class ONLY orchestrates.  All physics,
       normalisation, and reward logic live in their respective modules.
    2. No raw config values scattered through code.  Every constant comes
       from ``EnvConfig`` or is computed once in __init__.
    3. Testable without real data: all data loaders have synthetic fallbacks.
    4. Multi-agent compatible from day 1: action/observation spaces are
       defined per station so the MARL wrapper (Phase 8) can call
       step_station() independently.

Episode Flow:
    reset()
    ├── Sample EV sessions from EVScheduleLoader (or synthetic)
    ├── Sample PV profile from PVLoader (or synthetic)
    ├── Load tariff from TariffLoader (or synthetic)
    ├── Initialise per-station BatteryDegradationEngines
    ├── Initialise BESS SOC
    └── Return initial observations (dict[station_id → np.ndarray])

    step(actions: dict[int, float])
    ├── For each station:
    │   ├── Apply action → clamp power → update EV SOC
    │   ├── Step BatteryDegradationEngine → DegradationStepResult
    │   ├── Compute raw reward components
    │   ├── Call RewardManager → RewardStep
    │   ├── Call ObservationBuilder → obs vector
    │   └── Record step in DiagnosticsLogger
    ├── Update BESS SOC
    ├── Advance timestep
    ├── Check episode done
    └── Return (observations, rewards, dones, truncated, infos)

Action Space (per station):
    Box(low=-1.0, high=1.0, shape=(1,), dtype=float32)
    -1.0 = maximum V2G discharge
     0.0 = idle
    +1.0 = maximum charging
    Action is scaled linearly to physical power in kW.

Observation Space (per station):
    Box(low=-clip, high=clip, shape=(obs_dim,), dtype=float32)
    See ObservationBuilder for the full feature layout.

Usage Example:
    from config.schemas import EnvConfig, RewardConfig
    from utils.config_loader import ConfigLoader
    from environment.charging_station_env import ChargingStationEnvironment

    loader = ConfigLoader("config")
    env_cfg = loader.load_env_config()
    reward_cfg = loader.load_reward_config()  # separate config
    env = ChargingStationEnvironment(env_cfg, reward_config=reward_cfg)

    obs, info = env.reset(seed=42)
    while True:
        actions = {i: env.action_space.sample() for i in range(env.n_stations)}
        obs, rewards, dones, truncated, info = env.step(actions)
        if all(dones.values()):
            break

    print(env.diagnostics.summary_report())
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from config.schemas import EnvConfig, RewardConfig
from environment.battery_degradation import BatteryDegradationEngine
from environment.observation_builder import ObservationBuilder, ObservationInput
from environment.reward_manager import RewardManager, RawRewardComponents, RewardStep
from environment.diagnostics_logger import DiagnosticsLogger

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-station state container
# ---------------------------------------------------------------------------


@dataclass
class StationState:
    """Mutable state for a single charging station within one episode.

    Purpose:
        Encapsulates all episode-level mutable state for one station so that
        the environment can iterate cleanly over stations without carrying
        per-station state in disparate lists.

    Fields:
        station_id       : int — unique station index [0, n_stations)
        soc              : float — current EV SOC [0, 1] or -1 if no EV
        required_soc     : float — target departure SOC [0, 1]
        arrival_step     : int — timestep when EV arrived
        departure_step   : int — timestep when EV will depart
        ev_connected     : bool — whether an EV is currently at this station
        episode_energy_kwh : float — cumulative energy delivered this episode
        prev_action      : float — previous normalised action [-1, 1]
        prev_reward      : float — previous total reward scalar
        degradation_engine : BatteryDegradationEngine — per-station engine
    """

    station_id: int
    soc: float
    required_soc: float
    arrival_step: int
    departure_step: int
    ev_connected: bool
    episode_energy_kwh: float = 0.0
    prev_action: float = 0.0
    prev_reward: float = 0.0
    degradation_engine: BatteryDegradationEngine | None = None

    @property
    def remaining_steps(self) -> int:
        """Steps remaining until EV departure (0 if departed or no EV)."""
        # Computed externally by the env using current timestep
        return 0


# ---------------------------------------------------------------------------
# ChargingStationEnvironment
# ---------------------------------------------------------------------------


class ChargingStationEnvironment:
    """Multi-station EV charging environment with battery degradation.

    Purpose:
        Central simulation loop.  Orchestrates all sub-modules, maintains
        episode state, and exposes a gymnasium-compatible API.

    Inputs:
        config: ``EnvConfig`` — all physics, economic, and RL parameters.
        reward_config: ``RewardConfig`` — reward weights, normaliser settings.

    Outputs (per step):
        observations : dict[int, np.ndarray] — one obs vector per station
        rewards      : dict[int, float]       — one total reward per station
        dones        : dict[int, bool]        — episode-end flag per station
        truncated    : dict[int, bool]        — time-limit truncation per station
        infos        : dict[int, dict]        — raw/normalised reward breakdowns

    Design Rationale:
        - Each station has its OWN BatteryDegradationEngine (different EVs
          have different degradation histories).
        - The BESS is SHARED across all stations (one grid-scale battery).
        - RewardManager is SHARED across all stations (normaliser must see
          data from all stations for reliable statistics).
        - DiagnosticsLogger is SHARED (one record per episode for the whole env).
        - All data loaders use synthetic fallbacks so the environment is
          fully testable without dataset files.
    """

    def __init__(
        self,
        config: EnvConfig,
        reward_config: RewardConfig | None = None,
        use_synthetic_data: bool = False,
    ) -> None:
        """Initialise the environment.

        Args:
            config: ``EnvConfig`` with all physics and RL settings.
            reward_config: ``RewardConfig`` with reward weights and normaliser
                settings.  If None, uses default ``RewardConfig()``.
            use_synthetic_data: If True, skip all file I/O and use synthetic
                profiles.  Always True in unit tests.  The environment also
                falls back to synthetic data automatically if files are absent.
        """
        self._cfg = config
        self._reward_cfg = reward_config if reward_config is not None else RewardConfig()
        self._cs_cfg = config.charging_station
        self._bat_cfg = config.battery
        self._bess_cfg = config.bess
        self._obs_cfg = config.observation
        self._use_synthetic = use_synthetic_data

        # Derived constants
        self._n_stations: int = self._cs_cfg.num_stations
        self._T: int = self._cs_cfg.steps_per_episode
        self._dt_h: float = self._cs_cfg.timestep_hours
        self._max_charge_kw: float = self._cs_cfg.max_charge_power_kw
        self._max_discharge_kw: float = self._cs_cfg.max_discharge_power_kw
        self._charge_eff: float = self._cs_cfg.charging_efficiency
        self._discharge_eff: float = self._cs_cfg.discharging_efficiency
        self._min_soc_departure: float = self._cs_cfg.min_soc_at_departure
        self._pv_peak_kw: float = config.pv_peak_kw
        self._peak_threshold_kw: float = config.peak_demand_threshold_kw
        self._seed: int = config.seed

        # Sub-modules constructed once
        self._obs_builder = ObservationBuilder(self._obs_cfg, config)
        self._reward_manager = RewardManager(self._reward_cfg)
        self._diagnostics = DiagnosticsLogger(self._reward_cfg)

        # FIX: BatteryDegradationEngines are injected here once per station.
        # Previously they were created fresh inside reset(), which discarded
        # accumulated lifetime degradation history between episodes.
        # Now the same engine instances persist across episodes, correctly
        # accumulating degradation over the full training run.
        self._degradation_engines: list[BatteryDegradationEngine] = [
            BatteryDegradationEngine(self._bat_cfg)
            for _ in range(self._cs_cfg.num_stations)
        ]

        # Episode counter (increments each reset)
        self._episode_id: int = -1

        # Episode state — populated by reset()
        self._timestep: int = 0
        self._stations: list[StationState] = []
        self._bess_soc: float = self._bess_cfg.initial_soc
        self._buy_prices: np.ndarray = np.zeros(self._T)
        self._sell_prices: np.ndarray = np.zeros(self._T)
        self._pv_profile: np.ndarray = np.zeros(self._T)
        self._done: bool = False

        # RNG — seeded in reset()
        self._rng: np.random.Generator = np.random.default_rng(self._seed)

        # Pre-load data profiles (cached — never reloaded between episodes)
        self._all_buy_prices: np.ndarray | None = None
        self._all_sell_prices: np.ndarray | None = None
        self._all_pv_profiles: np.ndarray | None = None  # shape (n_days, T)
        self._ev_sessions_df = None
        self._data_ready: bool = False

        # FIX: EV schedule loader — pre-initialised once here, not lazily
        # inside _sample_ev_sessions() every episode.  Set to None when
        # use_synthetic_data=True so _sample_ev_sessions falls back cleanly.
        self._ev_loader = None

        logger.info(
            "ChargingStationEnvironment created: "
            "%d stations, %d steps/ep (%.1f h), obs_dim=%d",
            self._n_stations,
            self._T,
            self._cs_cfg.episode_length_hours,
            self._obs_builder.obs_dim,
        )

    # ------------------------------------------------------------------ #
    # Public read-only properties                                          #
    # ------------------------------------------------------------------ #

    @property
    def n_stations(self) -> int:
        """Number of charging stations (= number of MARL agents)."""
        return self._n_stations

    @property
    def obs_dim(self) -> int:
        """Observation vector dimension (same for all stations)."""
        return self._obs_builder.obs_dim

    @property
    def feature_names(self) -> list[str]:
        """Ordered list of observation feature names (for SHAP)."""
        return self._obs_builder.feature_names

    @property
    def timestep(self) -> int:
        """Current simulation timestep within the episode."""
        return self._timestep

    @property
    def episode_id(self) -> int:
        """Current episode index (increments each reset)."""
        return self._episode_id

    @property
    def diagnostics(self) -> DiagnosticsLogger:
        """Direct access to the shared DiagnosticsLogger."""
        return self._diagnostics

    @property
    def reward_manager(self) -> RewardManager:
        """Direct access to the shared RewardManager."""
        return self._reward_manager

    @property
    def action_low(self) -> float:
        """Lower bound of the normalised action space."""
        return -1.0

    @property
    def action_high(self) -> float:
        """Upper bound of the normalised action space."""
        return 1.0

    # ------------------------------------------------------------------ #
    # Data Loading (lazy, with synthetic fallback)                         #
    # ------------------------------------------------------------------ #

    def _ensure_data_loaded(self) -> None:
        """Load all data profiles once on first reset, or use synthetic."""
        if self._data_ready:
            return

        if self._use_synthetic:
            self._load_synthetic_data()
            self._data_ready = True
            return

        # Try real loaders — fall back to synthetic on any failure
        try:
            self._load_real_data()
        except Exception as exc:
            logger.warning(
                "Failed to load real data (%s). "
                "Falling back to synthetic profiles.",
                exc,
            )
            self._load_synthetic_data()
        self._data_ready = True

    def _load_synthetic_data(self) -> None:
        """Generate synthetic price and PV profiles for testing."""
        # Synthetic price: simple ToU structure, 96 steps
        buy = np.full(self._T, 0.10)
        peak_steps = list(range(68, 84))   # 17:00–21:00
        mid_steps  = list(range(28, 68))   # 07:00–17:00
        for s in peak_steps:
            if s < self._T:
                buy[s] = 0.28
        for s in mid_steps:
            if s < self._T:
                buy[s] = 0.14
        self._all_buy_prices = buy
        self._all_sell_prices = buy * 0.70

        # Synthetic PV: bell curve peaking at noon
        t = np.linspace(0, 1, self._T)
        pv = np.exp(-((t - 0.5) ** 2) / (2 * 0.08 ** 2))
        pv[:self._T // 4] = 0.0       # no sun 00:00–06:00
        pv[3 * self._T // 4:] = 0.0   # no sun 18:00–24:00
        pv = np.clip(pv, 0.0, 1.0)
        self._all_pv_profiles = pv[np.newaxis, :]  # (1, T)

        logger.debug("Synthetic data profiles generated: T=%d", self._T)

    def _load_real_data(self) -> None:
        """Load tariff, PV, and EV session data from disk.

        All loaders are initialised here and cached.  This method is called
        exactly once per environment instance (on first reset).  Subsequent
        resets read from the already-loaded caches — no file I/O occurs.
        """
        from data.tariff_loader import TariffLoader
        from data.pv_loader import PVLoader
        from data.ev_schedule_loader import EVScheduleLoader

        # ---- Tariff -------------------------------------------------------
        tariff_loader = TariffLoader(
            tariff_dir="data/price_data/PJM Electricity Prices"
                       "/PJM Electricity Prices/New folder",
        )
        buy_arr, sell_arr = tariff_loader.get_arrays()
        self._all_buy_prices = self._resize_profile(buy_arr, self._T)
        self._all_sell_prices = self._resize_profile(sell_arr, self._T)

        # ---- PV -----------------------------------------------------------
        try:
            pv_loader = PVLoader(pv_dir="data/pv_data/archive", plant_id=1)
            self._all_pv_profiles = pv_loader.get_all_daily_profiles()
            if self._all_pv_profiles.shape[1] != self._T:
                resized = np.array([
                    self._resize_profile(row, self._T)
                    for row in self._all_pv_profiles
                ])
                self._all_pv_profiles = resized
        except Exception as exc:
            logger.warning("PV data unavailable (%s); using synthetic PV.", exc)
            t = np.linspace(0, 1, self._T)
            pv = np.exp(-((t - 0.5) ** 2) / (2 * 0.08 ** 2))
            pv[:self._T // 4] = 0.0
            pv[3 * self._T // 4:] = 0.0
            self._all_pv_profiles = np.clip(pv, 0.0, 1.0)[np.newaxis, :]

        # ---- EV sessions --------------------------------------------------
        # FIX: Load the EV session loader once and cache it.
        # Previously _ev_sessions_df was never populated, so real EV data
        # was never used.  Now _ev_loader is set here and reused every episode.
        try:
            ev_battery_kwh = float(
                self._bat_cfg.nominal_capacity_ah
                * self._bat_cfg.nominal_voltage
                / 1000.0
            )
            self._ev_loader = EVScheduleLoader(
                ev_dir="data/ev_data",
                ev_battery_capacity_kwh=ev_battery_kwh,
                departure_soc_target=self._min_soc_departure,
            )
            logger.info("EVScheduleLoader initialised from data/ev_data")
        except Exception as exc:
            logger.warning(
                "EVScheduleLoader unavailable (%s); will use synthetic sessions.",
                exc,
            )
            self._ev_loader = None

        logger.info(
            "Real data loaded: T=%d, pv_profiles=%d, ev_loader=%s",
            self._T,
            len(self._all_pv_profiles),
            "ok" if self._ev_loader is not None else "synthetic fallback",
        )

    @staticmethod
    def _resize_profile(arr: np.ndarray, target_len: int) -> np.ndarray:
        """Resize a 1-D profile array to target_len via linear interpolation."""
        if len(arr) == target_len:
            return arr.copy()
        x_old = np.linspace(0, 1, len(arr))
        x_new = np.linspace(0, 1, target_len)
        return np.interp(x_new, x_old, arr)

    # ------------------------------------------------------------------ #
    # Reset                                                                #
    # ------------------------------------------------------------------ #

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict[int, np.ndarray], dict[int, Any]]:
        """Reset the environment for a new episode.

        Args:
            seed: Optional RNG seed.  Overrides the config seed if provided.
            options: Optional dict (reserved for future use).

        Returns:
            Tuple of (observations, infos):
                observations: dict mapping station_id → initial obs np.ndarray
                infos: dict mapping station_id → empty dict
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._episode_id += 1
        self._timestep = 0
        self._done = False

        self._ensure_data_loaded()

        # Sample price and PV profiles for this episode
        self._sample_episode_profiles()

        # Sample EV sessions for all stations
        ev_sessions = self._sample_ev_sessions()

        # Build per-station state — reuse pre-created degradation engines
        # (FIX: don't create new engines per episode — accumulate lifetime degradation)
        self._stations = []
        for s_id in range(self._n_stations):
            session = ev_sessions[s_id]
            engine = self._degradation_engines[s_id]
            engine.reset()  # resets episode-level SOH delta but keeps lifetime cycles
            self._stations.append(
                StationState(
                    station_id=s_id,
                    soc=float(session["arrival_soc"]),
                    required_soc=float(session["required_soc"]),
                    arrival_step=int(session["arrival_step"]),
                    departure_step=int(session["departure_step"]),
                    ev_connected=True,
                    episode_energy_kwh=0.0,
                    prev_action=0.0,
                    prev_reward=0.0,
                    degradation_engine=engine,
                )
            )

        # Reset BESS
        self._bess_soc = self._bess_cfg.initial_soc

        logger.debug(
            "Episode %d started: T=%d, stations=%d",
            self._episode_id,
            self._T,
            self._n_stations,
        )

        observations = {
            s_id: self._build_obs(self._stations[s_id])
            for s_id in range(self._n_stations)
        }
        infos = {s_id: {} for s_id in range(self._n_stations)}
        return observations, infos

    # ------------------------------------------------------------------ #
    # Step                                                                 #
    # ------------------------------------------------------------------ #

    def step(
        self,
        actions: dict[int, float],
    ) -> tuple[
        dict[int, np.ndarray],
        dict[int, float],
        dict[int, bool],
        dict[int, bool],
        dict[int, dict],
    ]:
        """Advance the simulation by one timestep.

        Args:
            actions: Dict mapping station_id → normalised action in [-1, 1].
                     +1 = full charge, 0 = idle, -1 = full V2G discharge.

        Returns:
            Tuple of (observations, rewards, dones, truncated, infos).
            Each is a dict mapping station_id → value.

        Raises:
            RuntimeError: If step() is called before reset().
        """
        if self._episode_id < 0:
            raise RuntimeError(
                "step() called before reset().  Call env.reset() first."
            )
        if self._done:
            raise RuntimeError(
                "step() called after episode is done.  Call env.reset()."
            )

        t = self._timestep
        buy_price = float(self._buy_prices[t])
        sell_price = float(self._sell_prices[t])
        pv_kw = float(self._pv_profile[t]) * self._pv_peak_kw

        total_station_demand_kw = 0.0
        observations: dict[int, np.ndarray] = {}
        rewards: dict[int, float] = {}
        dones: dict[int, bool] = {}
        truncated: dict[int, bool] = {}
        infos: dict[int, dict] = {}

        for s_id in range(self._n_stations):
            station = self._stations[s_id]
            action = float(np.clip(actions.get(s_id, 0.0), -1.0, 1.0))

            # ---- Physics step -------------------------------------------
            (
                charge_kw,
                discharge_kw,
                delta_soc,
                energy_kwh,
            ) = self._apply_action(station, action)

            station.soc = float(np.clip(
                station.soc + delta_soc,
                self._bat_cfg.min_soc,
                self._bat_cfg.max_soc,
            ))
            station.episode_energy_kwh += abs(energy_kwh)
            total_station_demand_kw += charge_kw

            # ---- Battery degradation ------------------------------------
            deg_result = station.degradation_engine.step(  # type: ignore[union-attr]
                energy_kwh=energy_kwh,
                is_charging=(charge_kw > 0),
            )

            # ---- Remaining time -----------------------------------------
            remaining_steps = max(0, station.departure_step - t)

            # ---- Compute raw reward components --------------------------
            raw = self._compute_raw_reward(
                station=station,
                t=t,
                charge_kw=charge_kw,
                discharge_kw=discharge_kw,
                energy_kwh=energy_kwh,
                buy_price=buy_price,
                sell_price=sell_price,
                pv_kw=pv_kw,
                deg_result=deg_result,
                remaining_steps=remaining_steps,
            )

            reward_step = self._reward_manager.step(raw, update_stats=True)
            self._diagnostics.record_step(reward_step)

            # ---- Build observation ---------------------------------------
            degradation_feats = deg_result.features
            obs_input = ObservationInput(
                timestep=t,
                soc=station.soc,
                required_soc=station.required_soc,
                remaining_steps=remaining_steps,
                buy_price=buy_price,
                sell_price=sell_price,
                charging_power_kw=charge_kw,
                discharging_power_kw=discharge_kw,
                prev_action=station.prev_action,
                prev_reward=station.prev_reward,
                pv_kw=pv_kw,
                bess_soc=self._bess_soc,
                degradation_features=degradation_feats,
                ev_connected=station.ev_connected,
            )
            obs = self._obs_builder.build(obs_input)

            # ---- Check station done -------------------------------------
            station_done = (
                t >= station.departure_step
                or deg_result.is_end_of_life
            )
            station_truncated = (t >= self._T - 1) and not station_done

            # ---- Update station prev values for next step ---------------
            station.prev_action = action
            station.prev_reward = reward_step.total_reward

            observations[s_id] = obs
            rewards[s_id] = reward_step.total_reward
            dones[s_id] = station_done
            truncated[s_id] = station_truncated
            infos[s_id] = {
                "raw": reward_step.raw,
                "normalised": reward_step.normalised,
                "weighted": reward_step.weighted,
                "contributions": reward_step.contributions,
                "soc": station.soc,
                "soh": deg_result.soh,
                "charge_kw": charge_kw,
                "discharge_kw": discharge_kw,
                "remaining_steps": remaining_steps,
                "degradation_cost_usd": deg_result.degradation_cost_usd,
            }

        # ---- BESS update (simple dispatch: absorb excess PV) -----------
        self._update_bess(pv_kw=pv_kw, station_demand_kw=total_station_demand_kw)

        # ---- Advance timestep ------------------------------------------
        self._timestep += 1
        episode_done = self._timestep >= self._T
        self._done = episode_done

        if episode_done:
            self._diagnostics.end_episode(self._episode_id)
            logger.debug(
                "Episode %d completed at t=%d.",
                self._episode_id,
                self._timestep,
            )

        return observations, rewards, dones, truncated, infos

    # ------------------------------------------------------------------ #
    # Physics helpers                                                      #
    # ------------------------------------------------------------------ #

    def _apply_action(
        self,
        station: StationState,
        action: float,
    ) -> tuple[float, float, float, float]:
        """Convert normalised action to physical power, apply constraints.

        Args:
            station: Current station state.
            action: Normalised action in [-1, 1].

        Returns:
            Tuple of (charge_kw, discharge_kw, delta_soc, energy_kwh).
            charge_kw and discharge_kw are both non-negative.
            delta_soc is positive for charging, negative for discharging.
            energy_kwh is signed: positive = energy into battery.
        """
        if not station.ev_connected:
            return 0.0, 0.0, 0.0, 0.0

        charge_kw = 0.0
        discharge_kw = 0.0
        delta_soc = 0.0
        energy_kwh = 0.0

        # Compute nominal capacity in kWh
        nom_cap_kwh = (
            self._bat_cfg.nominal_capacity_ah
            * self._bat_cfg.nominal_voltage
            / 1000.0
        )

        if action > 0.0:
            # Charging
            desired_kw = action * self._max_charge_kw
            # SOC headroom constraint
            max_energy = (self._bat_cfg.max_soc - station.soc) * nom_cap_kwh
            max_energy_by_power = desired_kw * self._dt_h
            actual_energy = min(max_energy, max_energy_by_power)
            actual_energy = max(0.0, actual_energy)  # non-negative

            charge_kw = actual_energy / self._dt_h if self._dt_h > 0 else 0.0
            energy_kwh = actual_energy * self._charge_eff  # into battery
            delta_soc = energy_kwh / nom_cap_kwh if nom_cap_kwh > 0 else 0.0

        elif action < 0.0:
            # V2G discharging
            desired_kw = abs(action) * self._max_discharge_kw
            # SOC floor constraint
            max_energy = (station.soc - self._bat_cfg.min_soc) * nom_cap_kwh
            max_energy_by_power = desired_kw * self._dt_h
            actual_energy = min(max_energy, max_energy_by_power)
            actual_energy = max(0.0, actual_energy)

            discharge_kw = actual_energy / self._dt_h if self._dt_h > 0 else 0.0
            energy_kwh = -actual_energy / self._discharge_eff  # out of battery
            delta_soc = energy_kwh / nom_cap_kwh if nom_cap_kwh > 0 else 0.0

        return charge_kw, discharge_kw, delta_soc, energy_kwh

    def _compute_raw_reward(
        self,
        station: StationState,
        t: int,
        charge_kw: float,
        discharge_kw: float,
        energy_kwh: float,
        buy_price: float,
        sell_price: float,
        pv_kw: float,
        deg_result: Any,
        remaining_steps: int,
    ) -> RawRewardComponents:
        """Compute all seven raw reward components for one station at one step.

        Args:
            station: Current station state.
            t: Current timestep.
            charge_kw: Actual charging power [kW] (≥ 0).
            discharge_kw: Actual V2G discharge power [kW] (≥ 0).
            energy_kwh: Energy into (+) or out of (-) battery this step [kWh].
            buy_price: Electricity buy price [$/kWh].
            sell_price: V2G sell price [$/kWh].
            pv_kw: PV generation this step [kW].
            deg_result: DegradationStepResult from BatteryDegradationEngine.
            remaining_steps: Steps until EV departure.

        Returns:
            ``RawRewardComponents`` with all seven values.
        """
        # 1. Cost — electricity purchase cost (negative)
        charge_energy_grid_kwh = charge_kw * self._dt_h
        cost = -charge_energy_grid_kwh * buy_price

        # 2. V2G revenue — energy sold back to grid (positive)
        discharge_energy_kwh = discharge_kw * self._dt_h
        v2g = discharge_energy_kwh * sell_price

        # 3. Renewable utilisation — fraction of available PV used
        if pv_kw > 0:
            pv_available_kwh = pv_kw * self._dt_h
            pv_used_kwh = min(charge_energy_grid_kwh, pv_available_kwh)
            renewable = pv_used_kwh / pv_available_kwh
        else:
            renewable = 0.0

        # 4. Degradation cost — monetary SOH loss (negative)
        degradation = -deg_result.degradation_cost_usd

        # 5. Peak demand penalty (negative, applied to whole station)
        total_demand_kw = charge_kw  # per-station contribution
        if total_demand_kw > self._peak_threshold_kw / self._n_stations:
            excess_kw = (
                total_demand_kw - self._peak_threshold_kw / self._n_stations
            )
            peak = -excess_kw * buy_price * self._dt_h
        else:
            peak = 0.0

        # 6. Waiting penalty — EV connected but neither charging nor discharging
        if station.ev_connected and charge_kw == 0.0 and discharge_kw == 0.0:
            waiting = -1.0  # unit penalty per idle timestep
        else:
            waiting = 0.0

        # 7. Completion bonus — EV departs having met SOC target
        if t >= station.departure_step and station.ev_connected:
            if station.soc >= self._min_soc_departure:
                completion = 10.0   # large bonus for satisfied departure
            else:
                completion = -5.0  # penalty for unsatisfied departure
        else:
            completion = 0.0

        return RawRewardComponents(
            cost=cost,
            v2g=v2g,
            renewable=renewable,
            degradation=degradation,
            peak=peak,
            waiting=waiting,
            completion=completion,
        )

    def _update_bess(
        self,
        pv_kw: float,
        station_demand_kw: float,
    ) -> None:
        """Update BESS SOC with simple rule: absorb excess PV / supply deficit.

        The BESS acts as a buffer.  If PV > station demand, excess energy
        charges the BESS.  If PV < demand, the BESS discharges to cover.

        This is a simplified heuristic controller.  Phase 8 (MARL) will
        provide the BESS with its own learning agent.

        Args:
            pv_kw: Current PV generation [kW].
            station_demand_kw: Total demand across all stations [kW].
        """
        net_power_kw = pv_kw - station_demand_kw  # positive = surplus
        cap_kwh = self._bess_cfg.capacity_kwh
        dt = self._dt_h

        if net_power_kw > 0:
            # Surplus → charge BESS
            charge_kw = min(net_power_kw, self._bess_cfg.max_charge_power_kw)
            energy_in = charge_kw * dt * self._bess_cfg.charge_efficiency
            new_soc = self._bess_soc + energy_in / cap_kwh
            self._bess_soc = min(new_soc, self._bess_cfg.max_soc)
        else:
            # Deficit → discharge BESS
            discharge_kw = min(
                abs(net_power_kw), self._bess_cfg.max_discharge_power_kw
            )
            energy_out = discharge_kw * dt / self._bess_cfg.discharge_efficiency
            new_soc = self._bess_soc - energy_out / cap_kwh
            self._bess_soc = max(new_soc, self._bess_cfg.min_soc)

    # ------------------------------------------------------------------ #
    # Observation builder helper                                           #
    # ------------------------------------------------------------------ #

    def _build_obs(self, station: StationState) -> np.ndarray:
        """Build the initial observation for a station at episode start.

        Uses ObservationBuilder.build_zero() if the station has no active
        degradation engine yet (shouldn't happen, but defensive).

        Args:
            station: Station state at episode start.

        Returns:
            np.ndarray of shape (obs_dim,), dtype float32.
        """
        if station.degradation_engine is None:
            return self._obs_builder.build_zero()

        deg_feats = station.degradation_engine.get_degradation_features()
        remaining = max(0, station.departure_step - self._timestep)
        t = self._buy_prices[self._timestep] if self._timestep < self._T else 0.0
        s = self._sell_prices[self._timestep] if self._timestep < self._T else 0.0

        obs_input = ObservationInput(
            timestep=self._timestep,
            soc=station.soc,
            required_soc=station.required_soc,
            remaining_steps=remaining,
            buy_price=float(t),
            sell_price=float(s),
            charging_power_kw=0.0,
            discharging_power_kw=0.0,
            prev_action=0.0,
            prev_reward=0.0,
            pv_kw=float(self._pv_profile[self._timestep]) * self._pv_peak_kw
            if self._timestep < self._T else 0.0,
            bess_soc=self._bess_soc,
            degradation_features=deg_feats,
            ev_connected=station.ev_connected,
        )
        return self._obs_builder.build(obs_input)

    # ------------------------------------------------------------------ #
    # Episode sampling helpers                                             #
    # ------------------------------------------------------------------ #

    def _sample_episode_profiles(self) -> None:
        """Sample price and PV profiles for this episode."""
        assert self._all_buy_prices is not None

        # For now, use the single stored profile.
        # In multi-day training, different days would be sampled here.
        self._buy_prices = self._all_buy_prices.copy()
        self._sell_prices = self._all_sell_prices.copy()  # type: ignore[union-attr]

        # Sample a random PV day profile
        n_profiles = len(self._all_pv_profiles)  # type: ignore[arg-type]
        day_idx = int(self._rng.integers(0, n_profiles))
        self._pv_profile = self._all_pv_profiles[day_idx].copy()  # type: ignore[index]

    def _sample_ev_sessions(self) -> list[dict]:
        """Sample EV sessions for all stations for this episode.

        Uses the cached ``_ev_loader`` (initialised once in ``_load_real_data``)
        when real data is available, otherwise falls back to synthetic sessions.

        FIX: Previously a new EVScheduleLoader was created inside this method
        on every episode call.  Now the loader is pre-initialised and reused,
        eliminating repeated file I/O.

        Returns:
            List of session dicts, one per station, with keys:
            'arrival_soc', 'required_soc', 'arrival_step', 'departure_step'.
        """
        # Use synthetic path if synthetic mode or no loader available
        if self._use_synthetic or self._ev_loader is None:
            return self._synthetic_ev_sessions()

        # Real dataset sampling via cached loader
        try:
            sessions = self._ev_loader.sample_episode_sessions(
                n_stations=self._n_stations,
                rng=self._rng,
            )
            steps_per_hour = 60 // self._cs_cfg.timestep_minutes
            return [
                {
                    "arrival_soc": s.arrival_soc,
                    "required_soc": s.departure_soc_req,
                    "arrival_step": int(
                        s.connection_hour * steps_per_hour
                        + s.connection_minute // self._cs_cfg.timestep_minutes
                    ),
                    "departure_step": min(
                        int(
                            s.disconnect_hour * steps_per_hour
                            + s.disconnect_minute // self._cs_cfg.timestep_minutes
                        ),
                        self._T - 1,
                    ),
                }
                for s in sessions
            ]
        except Exception as exc:
            logger.warning(
                "EV session sampling failed (%s); using synthetic.", exc
            )
            return self._synthetic_ev_sessions()

    def _synthetic_ev_sessions(self) -> list[dict]:
        """Generate synthetic EV sessions for all stations.

        Generates varied arrival times, SOCs, and session lengths to
        give the agent a realistic and diverse training distribution.

        Returns:
            List of session dicts.
        """
        steps_per_hour = 60 // self._cs_cfg.timestep_minutes
        sessions = []
        for _ in range(self._n_stations):
            # Arrival: uniform between 07:00 and 18:00
            arrival_hour = int(self._rng.integers(7, 18))
            arrival_step = arrival_hour * steps_per_hour
            # Duration: 1–8 hours
            duration_steps = int(self._rng.integers(
                steps_per_hour, 8 * steps_per_hour + 1
            ))
            departure_step = min(arrival_step + duration_steps, self._T - 1)
            # Arrival SOC: 10–70%
            arrival_soc = float(self._rng.uniform(0.10, 0.70))
            sessions.append(
                {
                    "arrival_soc": arrival_soc,
                    "required_soc": self._min_soc_departure,
                    "arrival_step": arrival_step,
                    "departure_step": departure_step,
                }
            )
        return sessions

    # ------------------------------------------------------------------ #
    # Gym-compatible action / observation space descriptors                #
    # ------------------------------------------------------------------ #

    def action_space_bounds(self) -> tuple[float, float]:
        """Return (low, high) for the continuous action space."""
        return (-1.0, 1.0)

    def observation_space_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (low, high) arrays for the observation space."""
        clip = self._obs_cfg.obs_clip_range
        low = np.full(self.obs_dim, -clip, dtype=np.float32)
        high = np.full(self.obs_dim, clip, dtype=np.float32)
        return low, high

    # ------------------------------------------------------------------ #
    # Introspection                                                        #
    # ------------------------------------------------------------------ #

    def get_station_state(self, station_id: int) -> dict[str, Any]:
        """Return a snapshot of a station's current state.

        Args:
            station_id: Index in [0, n_stations).

        Returns:
            Dict with all current station state values.
        """
        if not self._stations:
            return {}
        s = self._stations[station_id]
        deg = s.degradation_engine
        return {
            "station_id": s.station_id,
            "soc": s.soc,
            "required_soc": s.required_soc,
            "arrival_step": s.arrival_step,
            "departure_step": s.departure_step,
            "ev_connected": s.ev_connected,
            "episode_energy_kwh": s.episode_energy_kwh,
            "prev_action": s.prev_action,
            "prev_reward": s.prev_reward,
            "soh": deg.soh if deg else 1.0,
            "equiv_cycles": deg.equiv_cycles if deg else 0.0,
        }

    def get_bess_soc(self) -> float:
        """Return the current BESS state of charge."""
        return self._bess_soc

    def __repr__(self) -> str:
        return (
            f"ChargingStationEnvironment("
            f"stations={self._n_stations}, "
            f"T={self._T}, "
            f"obs_dim={self.obs_dim}, "
            f"episode={self._episode_id})"
        )
