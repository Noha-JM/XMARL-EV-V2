"""
WandbLogger for XMARL-EV V2.

Purpose:
    Optional Weights & Biases (W&B) integration for experiment tracking.
    Designed as a no-op wrapper when W&B is disabled or not installed, so
    the Trainer never needs to guard its logging calls.

Design Rationale:
    The Trainer should call ``wandb_logger.log(metrics, step)`` at every
    logging point without checking whether W&B is enabled.  This module
    absorbs those calls silently when disabled.  This avoids scattering
    ``if self._use_wandb:`` guards throughout Trainer.

    W&B is made optional deliberately:
    - Not all research environments allow outbound network access.
    - W&B requires an account and API key.
    - The core training pipeline must function without it.

    Architecture:
        WandbLogger
        ├── _enabled  : bool (False → all methods are no-ops)
        ├── _run      : wandb.Run | None (only set if wandb installed + enabled)
        └── Public API: log(), finish(), log_artifact()

Usage Example:
    # In Trainer:
    self._wandb = WandbLogger(
        enabled=config.training.use_wandb,
        project="xmarl-ev-v2",
        run_name="ppo_baseline",
        config={"lr": 3e-4, "gamma": 0.99},
    )
    # Later in training loop:
    self._wandb.log({"train/return": 12.3, "train/loss": 0.04}, step=1000)
    # At end of training:
    self._wandb.finish()
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class WandbLogger:
    """Optional Weights & Biases logger with no-op fallback.

    Purpose:
        Wraps ``wandb.init``, ``wandb.log``, and ``wandb.finish`` so that
        the Trainer can call them unconditionally.  When W&B is disabled or
        unavailable, all calls are silent no-ops.

    Inputs:
        enabled: If False, all methods are no-ops.
        project: W&B project name.
        run_name: Human-readable name for this specific run.
        config: Flat dict of hyperparameters to log at run start.
        tags: Optional list of tags for filtering runs in the W&B dashboard.
        notes: Optional free-text description of the run.

    Outputs:
        Experiment tracked in W&B (if enabled and wandb installed).

    Design Rationale:
        - Lazy import: ``import wandb`` only when enabled.  This prevents
          ImportError for users who haven't installed wandb.
        - Graceful degradation: if wandb is installed but the API key is
          missing or the network is unavailable, init is attempted once and
          then permanently disabled on failure.

    Usage Example:
        wb = WandbLogger(enabled=True, project="xmarl-ev-v2", run_name="test")
        wb.log({"train/return": 42.0}, step=100)
        wb.finish()
    """

    def __init__(
        self,
        enabled: bool = False,
        project: str = "xmarl-ev-v2",
        run_name: str = "run",
        config: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        notes: str = "",
    ) -> None:
        self._enabled = enabled
        self._run: Any = None

        if not enabled:
            logger.debug("WandbLogger: W&B disabled by config.")
            return

        # Try to initialise W&B
        try:
            import wandb  # type: ignore[import]

            self._run = wandb.init(
                project=project,
                name=run_name,
                config=config or {},
                tags=tags or [],
                notes=notes,
                reinit=True,
            )
            logger.info(
                "W&B run initialised: project=%s, name=%s, url=%s",
                project,
                run_name,
                getattr(self._run, "url", "N/A"),
            )
        except ImportError:
            logger.warning(
                "wandb not installed; W&B logging disabled.  "
                "Install with: pip install wandb"
            )
            self._enabled = False
        except Exception as exc:
            logger.warning(
                "Failed to initialise W&B (%s); W&B logging disabled.  "
                "Check your API key and network connection.",
                exc,
            )
            self._enabled = False

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Log a dict of scalar metrics to W&B.

        Args:
            metrics: Dict mapping metric name → scalar value.
                     All values should be JSON-serialisable.
            step: Optional global step for the x-axis.  If None, W&B
                  uses its own internal step counter.

        If W&B is disabled, this is a no-op.
        """
        if not self._enabled or self._run is None:
            return
        try:
            import wandb  # type: ignore[import]

            wandb.log(metrics, step=step)
        except Exception as exc:
            logger.warning("W&B log failed: %s", exc)

    def log_artifact(
        self,
        path: str,
        name: str,
        artifact_type: str = "model",
        description: str = "",
    ) -> None:
        """Upload a file as a W&B artifact (e.g., model checkpoint).

        Args:
            path: Local file path to upload.
            name: Artifact name in W&B.
            artifact_type: W&B artifact type ('model', 'dataset', etc.).
            description: Human-readable description.

        If W&B is disabled, this is a no-op.
        """
        if not self._enabled or self._run is None:
            return
        try:
            import wandb  # type: ignore[import]

            artifact = wandb.Artifact(
                name=name,
                type=artifact_type,
                description=description,
            )
            artifact.add_file(path)
            self._run.log_artifact(artifact)
            logger.debug("W&B artifact uploaded: %s (%s)", name, path)
        except Exception as exc:
            logger.warning("W&B artifact upload failed: %s", exc)

    def finish(self) -> None:
        """Finalise and close the W&B run.

        Marks the run as complete in the W&B dashboard.
        If W&B is disabled, this is a no-op.
        """
        if not self._enabled or self._run is None:
            return
        try:
            self._run.finish()
            logger.info("W&B run finished.")
        except Exception as exc:
            logger.warning("W&B finish failed: %s", exc)

    # ------------------------------------------------------------------ #
    # Properties                                                           #
    # ------------------------------------------------------------------ #

    @property
    def enabled(self) -> bool:
        """Whether W&B logging is active."""
        return self._enabled

    @property
    def run_url(self) -> str | None:
        """Return the W&B dashboard URL for the current run, or None."""
        if self._run is None:
            return None
        return getattr(self._run, "url", None)

    def __repr__(self) -> str:
        if self._enabled and self._run is not None:
            return (
                f"WandbLogger(enabled=True, url={self.run_url})"
            )
        return f"WandbLogger(enabled={self._enabled})"
