"""
Configuration Schemas for XMARL-EV V2.

Purpose:
    Defines all configuration dataclasses for the XMARL-EV V2 project.
    Each dataclass corresponds to exactly one YAML configuration section.
    Separation of configuration from implementation is a core SOLID principle.

Design Rationale:
    - Dataclasses provide type safety and IDE auto-completion.
    - ``__post_init__`` validators catch misconfiguration at startup, not mid-run.
    - All defaults match sensible research baselines (NASA B0005 cell, PPO paper).
    - No constants are hardcoded elsewhere; every parameter lives in a schema.

Usage:
    from config.schemas import XMARLConfig, EnvConfig
    # Schemas are instantiated by ConfigLoader, not directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Environment Sub-Configs
# ---------------------------------------------------------------------------


@dataclass
class BatteryConfig:
    """Physical and economic parameters for the EV battery degradation model.

    Purpose:
        Fully parameterises the NASA ARC capacity-fade model without hardcoding
        any constants in ``BatteryDegradationEngine``.

    Inputs:
        All fields map 1-to-1 to YAML fields under ``battery:``.

    Outputs:
        Consumed by ``BatteryDegradationEngine`` only.

    NASA Capacity-Fade Model:
        ``Q(k) = Q_nominal × (1 - alpha × k^beta)``
        where ``k`` is the cycle number.  ``alpha`` and ``beta`` are empirical
        coefficients fitted from the NASA ARC B0005–B0018 dataset.

    Usage Example:
        cfg = BatteryConfig(alpha=0.0038, beta=0.73)
    """

    # --- Physical properties ---
    nominal_capacity_ah: float = 2.0
    """Nominal capacity in Amp-hours (NASA B0005 cell = 2.0 Ah)."""

    nominal_voltage: float = 3.6
    """Nominal cell voltage in Volts."""

    max_soc: float = 1.0
    """Maximum allowed state of charge [0, 1]."""

    min_soc: float = 0.0
    """Minimum allowed state of charge [0, 1]."""

    initial_soh: float = 1.0
    """Initial state of health at episode start (1.0 = brand-new cell)."""

    eol_soh_threshold: float = 0.8
    """End-of-life SOH threshold (80 % is industry standard)."""

    # --- Economic ---
    replacement_cost_usd_per_kwh: float = 150.0
    """Battery pack replacement cost in USD per kWh (used for monetary degradation)."""

    # --- NASA Capacity-Fade Coefficients ---
    alpha: float = 0.00524
    """Capacity fade coefficient (re-fitted from NASA ARC B0005 data: SOH(168)≈0.78,
    SOH(100)≈0.85). DO NOT change without re-fitting to the dataset."""

    beta: float = 0.73
    """Capacity fade exponent (fitted from NASA ARC data). DO NOT change without
    re-fitting to the dataset."""

    # --- Operational ---
    max_cycles: int = 500
    """Maximum number of charge–discharge cycles before end-of-life."""

    temperature_celsius: float = 25.0
    """Operating temperature.  Reserved for future temperature-dependent extensions."""

    def __post_init__(self) -> None:
        if not 0 < self.max_soc <= 1.0:
            raise ValueError(f"max_soc must be in (0, 1], got {self.max_soc}")
        if not 0.0 <= self.min_soc < self.max_soc:
            raise ValueError(
                f"min_soc must satisfy 0 ≤ min_soc < max_soc, "
                f"got min={self.min_soc}, max={self.max_soc}"
            )
        if not 0.0 < self.initial_soh <= 1.0:
            raise ValueError(f"initial_soh must be in (0, 1], got {self.initial_soh}")
        if not 0.0 < self.eol_soh_threshold < 1.0:
            raise ValueError(
                f"eol_soh_threshold must be in (0, 1), got {self.eol_soh_threshold}"
            )
        if self.alpha <= 0:
            raise ValueError(
                f"alpha (NASA fade coefficient) must be positive, got {self.alpha}"
            )
        if self.beta <= 0:
            raise ValueError(
                f"beta (NASA fade exponent) must be positive, got {self.beta}"
            )
        if self.replacement_cost_usd_per_kwh <= 0:
            raise ValueError(
                f"replacement_cost_usd_per_kwh must be positive, "
                f"got {self.replacement_cost_usd_per_kwh}"
            )
        if self.max_cycles <= 0:
            raise ValueError(f"max_cycles must be positive, got {self.max_cycles}")
        logger.debug("BatteryConfig validated successfully.")


@dataclass
class BESSConfig:
    """Configuration for the stationary Battery Energy Storage System (BESS).

    Purpose:
        The BESS is a grid-scale stationary battery at the charging station,
        separate from the EV battery.  It stores cheap renewable or off-peak
        energy and dispatches during peak demand.

    Design Rationale:
        BESS degradation is simplified (no NASA model) because its operational
        lifetime is much longer than EV batteries and is not the research focus.
    """

    capacity_kwh: float = 100.0
    """Total usable energy capacity in kWh."""

    max_charge_power_kw: float = 50.0
    """Maximum charge rate in kW."""

    max_discharge_power_kw: float = 50.0
    """Maximum discharge rate in kW."""

    initial_soc: float = 0.5
    """Initial state of charge [0, 1]."""

    min_soc: float = 0.1
    """Minimum allowed SOC [0, 1] (prevents deep discharge)."""

    max_soc: float = 0.9
    """Maximum allowed SOC [0, 1] (prevents overcharge)."""

    charge_efficiency: float = 0.95
    """Charging efficiency (accounts for AC/DC conversion losses)."""

    discharge_efficiency: float = 0.95
    """Discharging efficiency."""

    def __post_init__(self) -> None:
        if self.capacity_kwh <= 0:
            raise ValueError(f"capacity_kwh must be positive, got {self.capacity_kwh}")
        if not 0.0 <= self.min_soc < self.max_soc <= 1.0:
            raise ValueError(
                f"SOC bounds invalid: min={self.min_soc}, max={self.max_soc}"
            )
        if not 0.0 <= self.initial_soc <= 1.0:
            raise ValueError(f"initial_soc must be in [0, 1], got {self.initial_soc}")
        if not 0.0 < self.charge_efficiency <= 1.0:
            raise ValueError(
                f"charge_efficiency must be in (0, 1], got {self.charge_efficiency}"
            )
        if not 0.0 < self.discharge_efficiency <= 1.0:
            raise ValueError(
                f"discharge_efficiency must be in (0, 1], got {self.discharge_efficiency}"
            )


@dataclass
class ChargingStationConfig:
    """Operational parameters for the EV charging station.

    Purpose:
        Controls the physical constraints of each charging port and the
        simulation granularity (timestep, episode length, number of stations).

    Design Rationale:
        15-minute timesteps match real-world smart-meter data resolution.
        22 kW per station corresponds to a standard AC Level-2 charger.
        4 stations is the default for a meaningful MARL scenario.
    """

    num_stations: int = 4
    """Number of EV charging stations (= number of MARL agents in Phase 8+)."""

    max_charge_power_kw: float = 22.0
    """Maximum charging power per station in kW (AC Level-2 standard)."""

    max_discharge_power_kw: float = 11.0
    """Maximum V2G discharge power per station in kW."""

    charging_efficiency: float = 0.95
    """On-board charger efficiency (AC-to-DC losses)."""

    discharging_efficiency: float = 0.95
    """V2G discharging efficiency."""

    episode_length_hours: int = 24
    """Duration of one episode in hours (one full day by default)."""

    timestep_minutes: int = 15
    """Simulation timestep in minutes. Must divide 60 evenly."""

    min_soc_at_departure: float = 0.8
    """Minimum SOC that must be reached before EV departure (satisfaction metric)."""

    @property
    def timestep_hours(self) -> float:
        """Timestep converted to hours for energy calculations (kWh = kW × hours)."""
        return self.timestep_minutes / 60.0

    @property
    def steps_per_episode(self) -> int:
        """Total number of simulation steps in one episode."""
        return int(self.episode_length_hours * 60 / self.timestep_minutes)

    def __post_init__(self) -> None:
        if self.num_stations < 1:
            raise ValueError(
                f"num_stations must be at least 1, got {self.num_stations}"
            )
        if self.max_charge_power_kw <= 0:
            raise ValueError(
                f"max_charge_power_kw must be positive, got {self.max_charge_power_kw}"
            )
        if self.max_discharge_power_kw <= 0:
            raise ValueError(
                f"max_discharge_power_kw must be positive, "
                f"got {self.max_discharge_power_kw}"
            )
        if self.episode_length_hours <= 0:
            raise ValueError(
                f"episode_length_hours must be positive, "
                f"got {self.episode_length_hours}"
            )
        if self.timestep_minutes <= 0 or (60 % self.timestep_minutes != 0):
            raise ValueError(
                f"timestep_minutes must be a positive divisor of 60, "
                f"got {self.timestep_minutes}"
            )
        if not 0.0 <= self.min_soc_at_departure <= 1.0:
            raise ValueError(
                f"min_soc_at_departure must be in [0, 1], "
                f"got {self.min_soc_at_departure}"
            )


@dataclass
class ObservationConfig:
    """Configuration for the ``ObservationBuilder``.

    Purpose:
        Allows ablation studies on feature subsets purely via config changes,
        without modifying ``ObservationBuilder`` source code.

    Design Rationale:
        Keeping observation config separate from environment config enables
        independent ablation of observation vs. reward architecture changes.
    """

    obs_clip_range: float = 10.0
    """Clip all normalised observation features to [-clip, +clip]."""

    use_time_encoding: bool = True
    """Use sinusoidal time encoding (sin/cos) instead of raw hour value."""

    include_pv_features: bool = True
    """Include PV generation in the observation vector."""

    include_bess_features: bool = True
    """Include BESS SOC in the observation vector."""

    include_degradation_features: bool = True
    """Include all 6 degradation-specific features.  Disable for ablation."""

    def __post_init__(self) -> None:
        if self.obs_clip_range <= 0:
            raise ValueError(
                f"obs_clip_range must be positive, got {self.obs_clip_range}"
            )


@dataclass
class EnvConfig:
    """Master environment configuration.

    Purpose:
        Single container passed to ``ChargingStationEnvironment`` at
        construction time.  The environment distributes sub-configs to its
        constituent modules (BatteryDegradationEngine, ObservationBuilder, etc.).

    Usage Example:
        loader = ConfigLoader("config")
        env_cfg = loader.load_env_config()
        env = ChargingStationEnvironment(env_cfg)
    """

    battery: BatteryConfig = field(default_factory=BatteryConfig)
    bess: BESSConfig = field(default_factory=BESSConfig)
    charging_station: ChargingStationConfig = field(
        default_factory=ChargingStationConfig
    )
    observation: ObservationConfig = field(default_factory=ObservationConfig)

    pv_peak_kw: float = 50.0
    """Peak installed PV capacity in kW at the charging station."""

    peak_demand_threshold_kw: float = 100.0
    """Grid demand threshold above which peak penalty applies."""

    seed: int = 42
    """Environment random seed (controls EV schedule sampling, noise)."""

    def __post_init__(self) -> None:
        if self.pv_peak_kw < 0:
            raise ValueError(
                f"pv_peak_kw must be non-negative, got {self.pv_peak_kw}"
            )
        if self.peak_demand_threshold_kw <= 0:
            raise ValueError(
                f"peak_demand_threshold_kw must be positive, "
                f"got {self.peak_demand_threshold_kw}"
            )


# ---------------------------------------------------------------------------
# Reward Configs
# ---------------------------------------------------------------------------


@dataclass
class RewardComponentConfig:
    """Configuration for a single reward component.

    Purpose:
        Each reward signal (cost, V2G, degradation, …) has its own weight
        and optional settings applied AFTER online normalisation.

    Design Rationale (V2 Core Fix):
        ``weight`` is applied AFTER ``RewardNormalizer`` brings each component
        to unit-variance.  Therefore the weight expresses genuine preference
        rather than compensating for numerical scale differences between
        raw components (the root cause of V1 failures).

    Usage Example:
        RewardComponentConfig(weight=2.0, enabled=True, clip_after_norm=5.0)
    """

    weight: float = 1.0
    """Multiplied against the NORMALISED component value.  Expresses priority."""

    enabled: bool = True
    """If False, this component always contributes 0 to the total reward."""

    clip_after_norm: Optional[float] = None
    """If set, the normalised value is clipped to [-clip, +clip] before weighting."""

    def __post_init__(self) -> None:
        if self.weight < 0.0:
            raise ValueError(
                f"Reward component weight must be non-negative, got {self.weight}"
            )
        if self.clip_after_norm is not None and self.clip_after_norm <= 0:
            raise ValueError(
                f"clip_after_norm must be positive if set, "
                f"got {self.clip_after_norm}"
            )


@dataclass
class RewardConfig:
    """Configuration for the full reward system.

    Purpose:
        Controls weights and normalisation settings for all seven reward
        components.  The entire reward architecture lives in config, not code.

    Design Rationale:
        Default weights are equal (1.0) except:
        - ``degradation``: 2.0  — battery health is the primary research focus
        - ``completion``:  1.5  — EV satisfaction is a hard user requirement
        - ``waiting``:     0.5  — soft penalty, less critical than others

        These are starting-point priors, easily overridden via YAML for ablation.
    """

    cost: RewardComponentConfig = field(
        default_factory=lambda: RewardComponentConfig(weight=1.0)
    )
    """Electricity purchase cost (negative reward)."""

    v2g: RewardComponentConfig = field(
        default_factory=lambda: RewardComponentConfig(weight=1.0)
    )
    """Vehicle-to-Grid revenue from selling energy back to the grid."""

    renewable: RewardComponentConfig = field(
        default_factory=lambda: RewardComponentConfig(weight=1.0)
    )
    """Renewable (PV) utilisation ratio."""

    degradation: RewardComponentConfig = field(
        default_factory=lambda: RewardComponentConfig(weight=2.0)
    )
    """Monetary cost of battery SOH loss (negative reward).  Higher weight because
    V1 showed this component was consistently ignored."""

    peak: RewardComponentConfig = field(
        default_factory=lambda: RewardComponentConfig(weight=1.0)
    )
    """Peak demand penalty when station demand exceeds threshold."""

    waiting: RewardComponentConfig = field(
        default_factory=lambda: RewardComponentConfig(weight=0.5)
    )
    """Penalty when an EV is connected but not charging (no V2G either)."""

    completion: RewardComponentConfig = field(
        default_factory=lambda: RewardComponentConfig(weight=1.5)
    )
    """Bonus when an EV departs having reached its target SOC."""

    normaliser_clip: float = 10.0
    """Global clip applied to each normalised component (prevents outlier dominance)."""

    dominance_warning_threshold: float = 0.5
    """DiagnosticsLogger emits a WARNING when any component exceeds this fraction
    of the total absolute reward signal."""

    def __post_init__(self) -> None:
        if not 0.0 < self.dominance_warning_threshold <= 1.0:
            raise ValueError(
                f"dominance_warning_threshold must be in (0, 1], "
                f"got {self.dominance_warning_threshold}"
            )
        if self.normaliser_clip <= 0:
            raise ValueError(
                f"normaliser_clip must be positive, got {self.normaliser_clip}"
            )


# ---------------------------------------------------------------------------
# Agent / Network Configs
# ---------------------------------------------------------------------------


@dataclass
class NetworkConfig:
    """Architecture configuration for a single neural network.

    Purpose:
        Policy and value networks can have independent architectures.
        No architecture logic lives in this class — only parameter values.

    Design Rationale:
        Orthogonal initialisation is empirically superior for PPO on continuous
        control tasks (Andrychowicz et al., 2020).  It is on by default.
    """

    hidden_dims: list[int] = field(default_factory=lambda: [256, 256])
    """List of hidden layer widths.  [256, 256] = two layers of 256 units."""

    activation: str = "tanh"
    """Activation function: 'tanh', 'relu', 'elu', 'gelu', 'leaky_relu'."""

    use_orthogonal_init: bool = True
    """Use orthogonal weight initialisation (recommended for PPO)."""

    use_layer_norm: bool = False
    """Apply LayerNorm after each hidden layer (optional stability improvement)."""

    # Continuous policy specific
    log_std_init: float = 0.0
    """Initial value of log standard deviation for Gaussian policy."""

    log_std_min: float = -4.0
    """Minimum log std (prevents policy collapse to a delta function)."""

    log_std_max: float = 1.0
    """Maximum log std (prevents excessively noisy policy)."""

    _VALID_ACTIVATIONS: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {"tanh", "relu", "elu", "gelu", "leaky_relu"}
        ),
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not self.hidden_dims:
            raise ValueError("hidden_dims must be a non-empty list.")
        if any(d <= 0 for d in self.hidden_dims):
            raise ValueError(
                f"All hidden_dims must be positive integers, got {self.hidden_dims}"
            )
        if self.activation not in self._VALID_ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {sorted(self._VALID_ACTIVATIONS)}, "
                f"got '{self.activation}'"
            )
        if self.log_std_min >= self.log_std_max:
            raise ValueError(
                f"log_std_min must be < log_std_max, "
                f"got min={self.log_std_min}, max={self.log_std_max}"
            )


@dataclass
class PPOConfig:
    """Proximal Policy Optimisation hyperparameters.

    Purpose:
        Contains every PPO hyperparameter.  No PPO constant is hardcoded in
        ``Trainer`` or ``PPOAgent`` — all come from this dataclass.

    Design Rationale:
        Default values follow Schulman et al. (2017) and the Stable-Baselines3
        implementation, which are well-validated baselines for continuous
        control.  LR scheduling is optional to support curriculum strategies.
    """

    learning_rate: float = 3e-4
    """Adam optimiser learning rate."""

    gamma: float = 0.99
    """Discount factor γ for future rewards."""

    gae_lambda: float = 0.95
    """GAE λ — controls bias–variance tradeoff in advantage estimation."""

    clip_epsilon: float = 0.2
    """PPO clipping parameter ε.  Constrains policy update magnitude."""

    value_loss_coef: float = 0.5
    """Coefficient on the value function loss term."""

    entropy_coef: float = 0.01
    """Entropy bonus coefficient.  Encourages exploration."""

    max_grad_norm: float = 0.5
    """Maximum gradient norm for gradient clipping."""

    n_epochs: int = 10
    """Number of gradient-update epochs per collected rollout."""

    batch_size: int = 64
    """Minibatch size for each gradient update step."""

    rollout_steps: int = 2048
    """Number of environment steps collected per rollout before updating."""

    lr_scheduler: Optional[str] = None
    """Learning rate schedule: 'linear', 'cosine', or None (constant)."""

    _VALID_SCHEDULERS: frozenset[Optional[str]] = field(
        default_factory=lambda: frozenset({None, "linear", "cosine"}),
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}"
            )
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")
        if not 0.0 < self.gae_lambda <= 1.0:
            raise ValueError(f"gae_lambda must be in (0, 1], got {self.gae_lambda}")
        if not 0.0 < self.clip_epsilon < 1.0:
            raise ValueError(
                f"clip_epsilon must be in (0, 1), got {self.clip_epsilon}"
            )
        if self.value_loss_coef <= 0:
            raise ValueError(
                f"value_loss_coef must be positive, got {self.value_loss_coef}"
            )
        if self.entropy_coef < 0:
            raise ValueError(
                f"entropy_coef must be non-negative, got {self.entropy_coef}"
            )
        if self.max_grad_norm <= 0:
            raise ValueError(
                f"max_grad_norm must be positive, got {self.max_grad_norm}"
            )
        if self.n_epochs <= 0:
            raise ValueError(f"n_epochs must be positive, got {self.n_epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.rollout_steps <= 0:
            raise ValueError(
                f"rollout_steps must be positive, got {self.rollout_steps}"
            )
        if self.lr_scheduler not in self._VALID_SCHEDULERS:
            raise ValueError(
                f"lr_scheduler must be one of {self._VALID_SCHEDULERS}, "
                f"got '{self.lr_scheduler}'"
            )


@dataclass
class AgentConfig:
    """Configuration for the PPOAgent.

    Purpose:
        Aggregates policy network, value network, and PPO configs.
        Defines the action space type and observation normalisation flag.

    Design Rationale:
        action_space_type defaults to 'continuous' for more expressive charging
        power control.  'discrete' is retained for ablation studies.
    """

    policy_network: NetworkConfig = field(default_factory=NetworkConfig)
    value_network: NetworkConfig = field(default_factory=NetworkConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    action_space_type: str = "continuous"
    """'continuous' (Gaussian policy) or 'discrete' (Categorical policy)."""

    n_discrete_actions: int = 5
    """Number of discrete action levels.  Only used when action_space_type='discrete'.
    Default: {fast-charge, slow-charge, idle, slow-discharge, fast-discharge}."""

    normalise_observations: bool = True
    """Apply RunningMeanStd to observation vectors before passing to networks."""

    _VALID_ACTION_TYPES: frozenset[str] = field(
        default_factory=lambda: frozenset({"continuous", "discrete"}),
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.action_space_type not in self._VALID_ACTION_TYPES:
            raise ValueError(
                f"action_space_type must be one of {self._VALID_ACTION_TYPES}, "
                f"got '{self.action_space_type}'"
            )
        if self.n_discrete_actions < 2:
            raise ValueError(
                f"n_discrete_actions must be >= 2, got {self.n_discrete_actions}"
            )


# ---------------------------------------------------------------------------
# Training Config
# ---------------------------------------------------------------------------


@dataclass
class TrainingConfig:
    """Full training-loop configuration.

    Purpose:
        Controls every aspect of the training run: duration, evaluation
        frequency, checkpointing, logging, and experiment metadata.
        No training constant is hardcoded in ``Trainer``.
    """

    total_timesteps: int = 1_000_000
    """Total environment interaction steps (budget for the training run)."""

    eval_frequency: int = 10_000
    """Run evaluation every N environment steps."""

    save_frequency: int = 50_000
    """Save a model checkpoint every N environment steps."""

    log_frequency: int = 1_000
    """Log training metrics every N environment steps."""

    n_eval_episodes: int = 10
    """Number of evaluation episodes per evaluation call."""

    seed: int = 42
    """Master random seed.  Controls all RNG sources via SeedManager."""

    device: str = "auto"
    """Compute device: 'auto' (prefer GPU), 'cpu', 'cuda', 'mps'."""

    use_wandb: bool = False
    """Enable Weights & Biases experiment tracking."""

    project_name: str = "xmarl-ev-v2"
    """W&B project name."""

    experiment_name: str = "baseline"
    """Identifies this run within the project (used for checkpoint dirs, logs)."""

    resume_from: Optional[str] = None
    """Path to a checkpoint directory to resume training from.  None = start fresh."""

    early_stopping_patience: Optional[int] = None
    """Stop training if mean episode return does not improve for this many evaluations.
    None disables early stopping."""

    _VALID_DEVICES: frozenset[str] = field(
        default_factory=lambda: frozenset({"auto", "cpu", "cuda", "mps"}),
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.total_timesteps <= 0:
            raise ValueError(
                f"total_timesteps must be positive, got {self.total_timesteps}"
            )
        if self.eval_frequency <= 0:
            raise ValueError(
                f"eval_frequency must be positive, got {self.eval_frequency}"
            )
        if self.save_frequency <= 0:
            raise ValueError(
                f"save_frequency must be positive, got {self.save_frequency}"
            )
        if self.n_eval_episodes <= 0:
            raise ValueError(
                f"n_eval_episodes must be positive, got {self.n_eval_episodes}"
            )
        if self.device not in self._VALID_DEVICES:
            raise ValueError(
                f"device must be one of {self._VALID_DEVICES}, got '{self.device}'"
            )
        if (
            self.early_stopping_patience is not None
            and self.early_stopping_patience <= 0
        ):
            raise ValueError(
                f"early_stopping_patience must be positive if set, "
                f"got {self.early_stopping_patience}"
            )


# ---------------------------------------------------------------------------
# Paths Config
# ---------------------------------------------------------------------------


@dataclass
class PathsConfig:
    """File-system path configuration.

    Purpose:
        Centralises every path so no module constructs paths manually.
        Paths are relative by default for portability; ``ConfigLoader``
        resolves them against the project root at runtime.
    """

    project_root: str = "."
    """Root directory of the XMARL-EV-V2 project."""

    data_dir: str = "data"
    """Root data directory."""

    nasa_dir: str = "data/nasa"
    """Directory containing NASA ARC battery discharge CSV files."""

    tariff_dir: str = "data/tariff"
    """Directory containing time-of-use electricity tariff profiles."""

    pv_dir: str = "data/pv"
    """Directory containing PV generation profiles."""

    ev_schedule_dir: str = "data/ev_schedules"
    """Directory containing EV arrival / departure / SOC requirement files."""

    results_dir: str = "results"
    """Root directory for all experiment outputs."""

    logs_dir: str = "results/logs"
    """Training and evaluation log files."""

    checkpoints_dir: str = "results/checkpoints"
    """Model checkpoint directories."""

    plots_dir: str = "results/plots"
    """Generated figures for paper and analysis."""

    explainability_dir: str = "results/explainability"
    """SHAP values, gradient attribution, and XAI artefacts."""

    diagnostics_dir: str = "results/diagnostics"
    """Per-episode reward diagnostics CSV / JSON files."""


# ---------------------------------------------------------------------------
# Master Config
# ---------------------------------------------------------------------------


@dataclass
class XMARLConfig:
    """Master configuration container for XMARL-EV V2.

    Purpose:
        Single point of truth for all configuration.  ``Trainer`` receives
        this object and distributes sub-configs to appropriate modules.

    Usage Example:
        loader = ConfigLoader("config")
        config = loader.load_all()
        trainer = Trainer(config)
    """

    env: EnvConfig = field(default_factory=EnvConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
