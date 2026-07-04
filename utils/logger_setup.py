"""
Structured Logging Setup for XMARL-EV V2.

Purpose:
    Provides a centralised logging configuration with:
    - JSON-formatted file logs for machine parsing and post-hoc analysis.
    - Human-readable console logs for real-time monitoring.
    - Per-module loggers with contextual fields (episode, step, agent_id).
    - Log rotation to prevent unbounded disk usage during long runs.

Design Rationale:
    ``print()`` is forbidden in this project per the software engineering
    requirements.  All output goes through Python's standard ``logging``
    module so that:
    1. Log level can be controlled globally without code changes.
    2. File and console output can be configured independently.
    3. Logs are machine-parseable for automated diagnostics analysis.

    Loggers are named ``xmarl_ev.<module_name>`` to allow fine-grained
    filtering by module.

Usage Example:
    # At program entry (once):
    from utils.logger_setup import setup_logging, get_logger
    setup_logging(log_dir="results/logs", experiment_name="baseline")

    # In every module:
    logger = get_logger(__name__)
    logger.info("Episode started", extra={"episode": 0})
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Root logger name used throughout the project
_ROOT_LOGGER_NAME = "xmarl_ev"

# Track whether setup has been called
_logging_configured: bool = False


# ---------------------------------------------------------------------------
# JSON Formatter
# ---------------------------------------------------------------------------


class _JSONFormatter(logging.Formatter):
    """Formats log records as JSON objects for structured file logging.

    Each log line is a valid JSON object containing:
    - timestamp (ISO 8601 UTC)
    - level, logger name, message
    - source location (module, function, line)
    - any extra fields passed via ``logging.info(..., extra={...})``
    """

    # Fields that are standard LogRecord attributes (not extra)
    _SKIP_FIELDS: frozenset[str] = frozenset(
        {
            "name", "msg", "args", "created", "filename", "funcName",
            "levelname", "levelno", "lineno", "module", "msecs",
            "pathname", "process", "processName", "relativeCreated",
            "thread", "threadName", "exc_info", "exc_text", "stack_info",
            "message", "taskName",
        }
    )

    def format(self, record: logging.LogRecord) -> str:
        record.message = record.getMessage()
        entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.message,
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Attach any extra context fields (e.g. episode, step, agent_id)
        for key, value in record.__dict__.items():
            if key not in self._SKIP_FIELDS:
                try:
                    json.dumps(value)  # check JSON-serialisable
                    entry[key] = value
                except (TypeError, ValueError):
                    entry[key] = str(value)

        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(entry, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Human-Readable Formatter
# ---------------------------------------------------------------------------


class _ConsoleFormatter(logging.Formatter):
    """Compact, colour-free human-readable formatter for console output."""

    _FMT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    _DATEFMT = "%H:%M:%S"

    def __init__(self) -> None:
        super().__init__(fmt=self._FMT, datefmt=self._DATEFMT)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def setup_logging(
    log_dir: str | Path,
    experiment_name: str,
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    max_bytes: int = 50 * 1024 * 1024,   # 50 MB per log file
    backup_count: int = 5,
) -> None:
    """Configure project-wide logging.  Call exactly once at program entry.

    Creates two handlers on the ``xmarl_ev`` root logger:
    - A rotating file handler writing JSON to ``<log_dir>/<experiment_name>.log``.
    - A stream handler writing human-readable output to ``stdout``.

    Args:
        log_dir: Directory where log files will be stored.
        experiment_name: Used as the log file base name.
        console_level: Minimum level for console output (default INFO).
        file_level: Minimum level for file output (default DEBUG).
        max_bytes: Maximum size of a single log file before rotation.
        backup_count: Number of rotated log files to keep.

    Example:
        setup_logging("results/logs", "ppo_baseline", console_level=logging.DEBUG)
    """
    global _logging_configured  # noqa: PLW0603

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger(_ROOT_LOGGER_NAME)
    root.setLevel(logging.DEBUG)   # handlers control effective level

    # Avoid adding duplicate handlers if called more than once
    if _logging_configured:
        root.warning("setup_logging called more than once; ignoring duplicate call.")
        return

    # ---- File handler (JSON, rotating) -----------------------------------
    log_path = log_dir / f"{experiment_name}.log"
    file_handler = logging.handlers.RotatingFileHandler(
        filename=str(log_path),
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(file_level)
    file_handler.setFormatter(_JSONFormatter())
    root.addHandler(file_handler)

    # ---- Console handler (human-readable) --------------------------------
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(_ConsoleFormatter())
    root.addHandler(console_handler)

    _logging_configured = True
    root.info(
        "Logging configured. File: %s | Console level: %s",
        log_path,
        logging.getLevelName(console_level),
    )


def get_logger(name: str) -> logging.Logger:
    """Return a logger scoped under the project root namespace.

    Args:
        name: Typically ``__name__`` of the calling module.
              If it already starts with ``xmarl_ev``, it is used as-is.

    Returns:
        A ``logging.Logger`` instance named ``xmarl_ev.<name>``.

    Example:
        logger = get_logger(__name__)
        logger.info("BatteryDegradationEngine initialised.")
    """
    if name.startswith(_ROOT_LOGGER_NAME):
        return logging.getLogger(name)
    # Strip any leading project-path prefix and use the module name only
    short_name = name.split(".")[-1] if "." in name else name
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{short_name}")


def configure_third_party_loggers(level: int = logging.WARNING) -> None:
    """Suppress noisy third-party library loggers.

    Sets external library loggers (matplotlib, shap, etc.) to WARNING+
    so they do not pollute the project logs.

    Args:
        level: Minimum logging level for third-party loggers.
    """
    noisy_loggers = [
        "matplotlib",
        "PIL",
        "shap",
        "torch",
        "numba",
        "urllib3",
        "fsspec",
    ]
    for lib_name in noisy_loggers:
        logging.getLogger(lib_name).setLevel(level)
