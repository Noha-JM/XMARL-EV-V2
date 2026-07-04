"""
Configuration Loader for XMARL-EV V2.

Purpose:
    Loads YAML configuration files from the ``config/`` directory and converts
    them into strongly-typed dataclass instances defined in ``config.schemas``.

Design Rationale:
    - A dedicated loader class separates the concerns of (a) reading raw YAML
      and (b) enforcing type safety, from (c) the actual configuration schema.
    - Deep-merge support allows per-experiment YAML overrides without duplicating
      the entire base config (useful for hyperparameter sweeps).
    - The ``_dict_to_dataclass`` converter handles nested dataclasses, Optional
      fields, and list fields transparently.
    - If a field is missing from YAML, the dataclass default is used silently
      (not an error) — this allows minimal override files.

Usage Example:
    # Load all configs from the default config/ directory:
    loader = ConfigLoader(config_dir="config")
    config = loader.load_all()

    # Load with per-experiment overrides:
    overrides = {"training": {"total_timesteps": 500_000, "seed": 7}}
    config = loader.load_all(overrides=overrides)

    # Load a single sub-config:
    env_config = loader.load_env_config()
"""

from __future__ import annotations

import logging
import types as builtin_types
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

from config.schemas import (
    AgentConfig,
    EnvConfig,
    NetworkConfig,
    PathsConfig,
    PPOConfig,
    RewardConfig,
    TrainingConfig,
    XMARLConfig,
)

logger = logging.getLogger(__name__)

# Module-level dict used to resolve forward references in get_type_hints
_SCHEMA_NAMESPACE = None  # populated lazily


def _get_schema_namespace() -> dict[str, Any]:
    """Return the schemas module globals for resolving type hints."""
    global _SCHEMA_NAMESPACE  # noqa: PLW0603
    if _SCHEMA_NAMESPACE is None:
        import config.schemas as _schemas_mod

        _SCHEMA_NAMESPACE = vars(_schemas_mod)
    return _SCHEMA_NAMESPACE


class ConfigLoader:
    """Loads YAML config files and converts them to typed dataclass instances.

    Purpose:
        Single entry point for all configuration loading.  Shields the rest
        of the codebase from YAML parsing and type-coercion concerns.

    Inputs:
        config_dir: Path to the ``config/`` directory containing YAML files.

    Outputs:
        Typed dataclass instances (``XMARLConfig``, ``EnvConfig``, etc.).

    Usage Example:
        loader = ConfigLoader("config")
        full_config = loader.load_all()
        env_config = loader.load_env_config()

    Design Rationale:
        Instance methods allow the loader to be injected as a dependency and
        mocked in unit tests, unlike module-level functions.
    """

    # ---- YAML filename constants ----------------------------------------
    _ENV_FILE: str = "env_config.yaml"
    _AGENT_FILE: str = "agent_config.yaml"
    _REWARD_FILE: str = "reward_config.yaml"
    _TRAINING_FILE: str = "training_config.yaml"
    _PATHS_FILE: str = "paths_config.yaml"

    def __init__(self, config_dir: str | Path = "config") -> None:
        self.config_dir: Path = Path(config_dir)
        if not self.config_dir.exists():
            raise FileNotFoundError(
                f"Config directory not found: {self.config_dir.resolve()}"
            )
        logger.debug("ConfigLoader initialised with config_dir=%s", self.config_dir)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def load_all(
        self, overrides: dict[str, Any] | None = None
    ) -> XMARLConfig:
        """Load all five config files and return a master ``XMARLConfig``.

        Args:
            overrides: Optional nested dict of overrides applied on top of
                the YAML values.  Structure mirrors the YAML hierarchy.
                Example: ``{"training": {"seed": 7}, "reward": {"degradation": {"weight": 3.0}}}``

        Returns:
            Fully populated and validated ``XMARLConfig`` dataclass.
        """
        overrides = overrides or {}

        config = XMARLConfig(
            env=self.load_env_config(overrides.get("env")),
            agent=self.load_agent_config(overrides.get("agent")),
            reward=self.load_reward_config(overrides.get("reward")),
            training=self.load_training_config(overrides.get("training")),
            paths=self.load_paths_config(overrides.get("paths")),
        )
        logger.info("All configs loaded successfully.")
        return config

    def load_env_config(
        self, overrides: dict[str, Any] | None = None
    ) -> EnvConfig:
        """Load ``env_config.yaml`` into an ``EnvConfig`` dataclass.

        Args:
            overrides: Optional dict of field overrides.

        Returns:
            Validated ``EnvConfig`` instance.
        """
        return self._load_config(self._ENV_FILE, EnvConfig, overrides)

    def load_agent_config(
        self, overrides: dict[str, Any] | None = None
    ) -> AgentConfig:
        """Load ``agent_config.yaml`` into an ``AgentConfig`` dataclass."""
        return self._load_config(self._AGENT_FILE, AgentConfig, overrides)

    def load_reward_config(
        self, overrides: dict[str, Any] | None = None
    ) -> RewardConfig:
        """Load ``reward_config.yaml`` into a ``RewardConfig`` dataclass."""
        return self._load_config(self._REWARD_FILE, RewardConfig, overrides)

    def load_training_config(
        self, overrides: dict[str, Any] | None = None
    ) -> TrainingConfig:
        """Load ``training_config.yaml`` into a ``TrainingConfig`` dataclass."""
        return self._load_config(self._TRAINING_FILE, TrainingConfig, overrides)

    def load_paths_config(
        self, overrides: dict[str, Any] | None = None
    ) -> PathsConfig:
        """Load ``paths_config.yaml`` into a ``PathsConfig`` dataclass."""
        return self._load_config(self._PATHS_FILE, PathsConfig, overrides)

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _load_config(
        self,
        filename: str,
        cls: type,
        overrides: dict[str, Any] | None,
    ) -> Any:
        """Load a YAML file, apply overrides, and convert to a dataclass.

        Args:
            filename: YAML file name (relative to ``config_dir``).
            cls: Target dataclass type.
            overrides: Optional override dict.

        Returns:
            Instance of ``cls`` populated from YAML + overrides.
        """
        raw = self._load_yaml(filename)
        if overrides:
            raw = self._deep_merge(raw, overrides)
        instance = self._dict_to_dataclass(cls, raw)
        logger.debug("Loaded %s from %s", cls.__name__, filename)
        return instance

    def _load_yaml(self, filename: str) -> dict[str, Any]:
        """Parse a YAML file from the config directory.

        Args:
            filename: YAML file name relative to ``config_dir``.

        Returns:
            Parsed dict (empty dict if file is empty).

        Raises:
            FileNotFoundError: If the file does not exist.
            yaml.YAMLError: If the file is not valid YAML.
        """
        path = self.config_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Config file not found: {path.resolve()}\n"
                f"Make sure you have created all YAML files under '{self.config_dir}/'."
            )
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return data or {}

    @staticmethod
    def _deep_merge(
        base: dict[str, Any], override: dict[str, Any]
    ) -> dict[str, Any]:
        """Recursively merge ``override`` into ``base``.

        Override keys take priority.  Nested dicts are merged recursively.
        Lists and scalars in ``override`` replace those in ``base`` entirely.

        Args:
            base: Base configuration dict (from YAML).
            override: Override dict (from caller).

        Returns:
            New merged dict (``base`` is not mutated).
        """
        result = base.copy()
        for key, value in override.items():
            if (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = ConfigLoader._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    @staticmethod
    def _dict_to_dataclass(cls: type, data: dict[str, Any]) -> Any:
        """Recursively convert a dict to a typed dataclass instance.

        Handles:
        - Missing fields: uses dataclass default (not an error).
        - Nested dataclasses: converts recursively.
        - ``Optional[X]`` and ``X | None`` types: passes ``None`` through.
        - ``list[X]`` fields: kept as-is (no element coercion).

        Args:
            cls: Target dataclass type.
            data: Raw dict (from YAML or overrides).

        Returns:
            Instance of ``cls``.
        """
        if not is_dataclass(cls):
            return data

        namespace = _get_schema_namespace()
        try:
            type_hints = get_type_hints(cls, globalns=namespace, localns=namespace)
        except Exception as exc:
            logger.warning(
                "get_type_hints failed for %s (%s); falling back to field types.",
                cls.__name__,
                exc,
            )
            type_hints = {f.name: f.type for f in fields(cls)}

        kwargs: dict[str, Any] = {}

        for dc_field in fields(cls):
            name = dc_field.name
            if name not in data:
                # Missing from YAML → let the dataclass use its default
                continue

            value = data[name]
            field_type = type_hints.get(name)

            if field_type is None:
                kwargs[name] = value
                continue

            # ---- Resolve Optional / Union --------------------------------
            is_opt, inner_type = ConfigLoader._unwrap_optional(field_type)
            if is_opt:
                if value is None:
                    kwargs[name] = None
                    continue
                field_type = inner_type  # process as the inner type

            # ---- Recursively convert nested dataclasses ------------------
            if is_dataclass(field_type) and isinstance(value, dict):
                kwargs[name] = ConfigLoader._dict_to_dataclass(field_type, value)
            else:
                kwargs[name] = value

        try:
            return cls(**kwargs)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Failed to instantiate {cls.__name__} from config: {exc}\n"
                f"Data: {data}"
            ) from exc

    @staticmethod
    def _unwrap_optional(
        field_type: Any,
    ) -> tuple[bool, Any]:
        """Detect Optional[X] or X | None and return (True, X).

        Returns (False, field_type) for non-Optional types.

        Supports both:
        - ``typing.Optional[X]`` / ``Union[X, None]``  (Python 3.9+)
        - ``X | None``  (``types.UnionType``, Python 3.10+)
        """
        # --- typing.Union / typing.Optional ---
        origin = get_origin(field_type)
        if origin is Union:
            args = get_args(field_type)
            non_none = [a for a in args if a is not type(None)]
            if len(non_none) == 1 and type(None) in args:
                return True, non_none[0]

        # --- X | None (types.UnionType, Python 3.10+) ---
        if isinstance(field_type, builtin_types.UnionType):
            args = get_args(field_type)
            non_none = [a for a in args if a is not type(None)]
            if len(non_none) == 1 and type(None) in args:
                return True, non_none[0]

        return False, field_type
