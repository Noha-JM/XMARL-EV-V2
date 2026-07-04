"""
environment package — XMARL-EV V2.

Modules (built in Phase 4–7):
    battery_degradation    — BatteryDegradationEngine (NASA model)
    observation_builder    — ObservationBuilder (normalised state vector)
    reward_normalizer      — RewardNormalizer (per-component Welford stats)
    reward_manager         — RewardManager (normalise → weight → sum)
    diagnostics_logger     — DiagnosticsLogger (per-episode reward diagnostics)
    charging_station_env   — ChargingStationEnvironment (orchestrator)
"""

from environment.battery_degradation import (
    BatteryDegradationEngine,
    BatteryState,
    DegradationStepResult,
)
from environment.observation_builder import ObservationBuilder, ObservationInput
from environment.reward_normalizer import RewardNormalizer, COMPONENT_NAMES
from environment.reward_manager import (
    RewardManager,
    RawRewardComponents,
    RewardStep,
)
from environment.diagnostics_logger import DiagnosticsLogger, EpisodeDiagnostics
from environment.charging_station_env import (
    ChargingStationEnvironment,
    StationState,
)

__all__ = [
    # Phase 4
    "BatteryDegradationEngine",
    "BatteryState",
    "DegradationStepResult",
    # Phase 5
    "ObservationBuilder",
    "ObservationInput",
    # Phase 6
    "RewardNormalizer",
    "COMPONENT_NAMES",
    "RewardManager",
    "RawRewardComponents",
    "RewardStep",
    "DiagnosticsLogger",
    "EpisodeDiagnostics",
    # Phase 7
    "ChargingStationEnvironment",
    "StationState",
]
