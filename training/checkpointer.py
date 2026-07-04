"""
Checkpointer for XMARL-EV V2.

Purpose:
    Manages model checkpoint persistence: saving, loading, and directory
    management.  Separates all I/O concerns from the Trainer so that
    Trainer.train() has no file-system logic.

Design Rationale:
    - Each checkpoint is a directory containing:
        agent.pt               — PPOAgent state dict (policy, value, optimiser, obs_rms)
        reward_normalizer.json — RewardNormalizer running statistics (per-component
                                  Welford mean/variance).  Saved separately from the
                                  agent so it can be inspected and analysed without
                                  loading PyTorch weights.
        metadata.json          — episode count, timestep count, wall time, best return
    - Checkpoints are named ``step_{N}/`` for easy identification.
    - A ``best/`` directory always contains a copy of the highest-return checkpoint.
    - The Checkpointer never modifies agent or environment state — it only
      reads/writes files.

Why save RewardNormalizer separately?
    The RewardNormalizer accumulates Welford statistics across the ENTIRE training
    run.  If these statistics are lost on resume, the normaliser warm-up restarts
    from scratch, producing a distribution shift that destabilises the resumed run.
    Persisting the normaliser state alongside the agent weights ensures seamless
    resume behaviour.

Usage Example:
    from training.checkpointer import Checkpointer
    from environment.reward_manager import RewardManager

    ckpt = Checkpointer(base_dir="results/checkpoints/ppo_baseline")
    ckpt.save(agent, reward_manager=reward_mgr, metadata={"step": 50000})
    agent, reward_mgr, metadata = ckpt.load_latest(agent, reward_manager=reward_mgr)
    agent, reward_mgr, metadata = ckpt.load_best(agent, reward_manager=reward_mgr)
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)


class Checkpointer:
    """Checkpoint persistence manager.

    Purpose:
        Handles all file I/O for model checkpoints including both the
        PPOAgent neural network weights and the RewardManager's normaliser
        statistics.

    Inputs:
        base_dir: Root directory for this experiment's checkpoints.
        max_to_keep: Maximum number of checkpoint directories to keep
            (oldest are deleted).  None = keep all.

    Design Rationale:
        - ``max_to_keep`` prevents disk exhaustion during long training runs.
        - ``best/`` directory is always maintained for the highest-return model.
        - Metadata is stored as plain JSON so it's human-readable and
          inspectable without PyTorch.
        - RewardNormalizer state is stored as JSON (not .pt) because it contains
          only Python scalars — no tensors.  This makes it trivially inspectable.
    """

    AGENT_FILENAME: str = "agent.pt"
    REWARD_NORMALIZER_FILENAME: str = "reward_normalizer.json"
    METADATA_FILENAME: str = "metadata.json"
    BEST_DIR_NAME: str = "best"

    def __init__(
        self,
        base_dir: str | Path,
        max_to_keep: int | None = 5,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.max_to_keep = max_to_keep

        self.base_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Checkpointer initialised: %s", self.base_dir)

    # ------------------------------------------------------------------ #
    # Save                                                                 #
    # ------------------------------------------------------------------ #

    def save(
        self,
        agent: Any,
        metadata: dict[str, Any],
        reward_manager: Any | None = None,
        is_best: bool = False,
    ) -> Path:
        """Save agent checkpoint, optional reward normalizer state, and metadata.

        Args:
            agent: PPOAgent instance with ``state_dict()`` method.
            metadata: Dict with training progress info (step, return, etc.).
            reward_manager: Optional ``RewardManager`` instance.  If provided,
                its normaliser statistics are saved to
                ``reward_normalizer.json`` in the checkpoint directory.
                These statistics MUST be restored on resume to prevent
                normaliser distribution shift.
            is_best: If True, also copy to the ``best/`` directory.

        Returns:
            Path to the saved checkpoint directory.
        """
        step = metadata.get("step", 0)
        ckpt_dir = self.base_dir / f"step_{step}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Save agent neural network state
        agent_path = ckpt_dir / self.AGENT_FILENAME
        torch.save(agent.state_dict(), str(agent_path))

        # Save reward normalizer statistics (JSON — no tensors)
        if reward_manager is not None:
            norm_path = ckpt_dir / self.REWARD_NORMALIZER_FILENAME
            normalizer_state = reward_manager.state_dict()
            with open(norm_path, "w") as f:
                json.dump(normalizer_state, f, indent=2, default=str)
            logger.debug("RewardNormalizer state saved to %s", norm_path)

        # Save metadata
        meta = {
            **metadata,
            "save_time": time.time(),
            "save_time_human": time.strftime("%Y-%m-%d %H:%M:%S"),
            "has_reward_normalizer": reward_manager is not None,
        }
        meta_path = ckpt_dir / self.METADATA_FILENAME
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)

        logger.info("Checkpoint saved: %s", ckpt_dir)

        # Update best if requested
        if is_best:
            self._save_best(ckpt_dir)

        # Cleanup old checkpoints
        self._cleanup_old()

        return ckpt_dir

    def _save_best(self, source_dir: Path) -> None:
        """Copy a checkpoint to the ``best/`` directory.

        Args:
            source_dir: Path to the checkpoint directory to copy.
        """
        best_dir = self.base_dir / self.BEST_DIR_NAME
        if best_dir.exists():
            shutil.rmtree(best_dir)
        shutil.copytree(source_dir, best_dir)
        logger.info("Best checkpoint updated: %s", best_dir)

    def _cleanup_old(self) -> None:
        """Remove oldest checkpoint directories exceeding max_to_keep."""
        if self.max_to_keep is None:
            return

        step_dirs = self._list_step_dirs()
        if len(step_dirs) <= self.max_to_keep:
            return

        # Sort by step number, remove oldest
        to_remove = step_dirs[: len(step_dirs) - self.max_to_keep]
        for d in to_remove:
            shutil.rmtree(d)
            logger.debug("Removed old checkpoint: %s", d)

    # ------------------------------------------------------------------ #
    # Load                                                                 #
    # ------------------------------------------------------------------ #

    def load_latest(
        self,
        agent: Any,
        reward_manager: Any | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Load the most recent checkpoint into the agent.

        Args:
            agent: PPOAgent instance to load state into.
            reward_manager: Optional ``RewardManager`` to restore normaliser
                statistics.  If None, normaliser state is not restored.

        Returns:
            Tuple of (agent, metadata).

        Raises:
            FileNotFoundError: If no checkpoints exist.
        """
        step_dirs = self._list_step_dirs()
        if not step_dirs:
            raise FileNotFoundError(
                f"No checkpoints found in {self.base_dir}"
            )

        latest_dir = step_dirs[-1]
        return self._load_from_dir(agent, latest_dir, reward_manager)

    def load_best(
        self,
        agent: Any,
        reward_manager: Any | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Load the best checkpoint into the agent.

        Args:
            agent: PPOAgent instance to load state into.
            reward_manager: Optional ``RewardManager`` to restore normaliser
                statistics.

        Returns:
            Tuple of (agent, metadata).

        Raises:
            FileNotFoundError: If no best checkpoint exists.
        """
        best_dir = self.base_dir / self.BEST_DIR_NAME
        if not best_dir.exists():
            raise FileNotFoundError(
                f"No best checkpoint found at {best_dir}"
            )
        return self._load_from_dir(agent, best_dir, reward_manager)

    def load_from_path(
        self,
        agent: Any,
        path: str | Path,
        reward_manager: Any | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Load a checkpoint from a specific directory.

        Args:
            agent: PPOAgent instance.
            path: Path to the checkpoint directory.
            reward_manager: Optional ``RewardManager`` to restore normaliser
                statistics.

        Returns:
            Tuple of (agent, metadata).
        """
        return self._load_from_dir(agent, Path(path), reward_manager)

    def _load_from_dir(
        self,
        agent: Any,
        ckpt_dir: Path,
        reward_manager: Any | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Load agent state, optional normaliser state, and metadata.

        Args:
            agent: PPOAgent to restore.
            ckpt_dir: Checkpoint directory path.
            reward_manager: Optional RewardManager to restore.

        Returns:
            Tuple of (agent, metadata).
        """
        agent_path = ckpt_dir / self.AGENT_FILENAME
        if not agent_path.exists():
            raise FileNotFoundError(f"Agent file not found: {agent_path}")

        state = torch.load(str(agent_path), map_location="cpu")
        agent.load_state_dict(state)

        # Restore reward normalizer statistics if available and requested
        if reward_manager is not None:
            norm_path = ckpt_dir / self.REWARD_NORMALIZER_FILENAME
            if norm_path.exists():
                with open(norm_path) as f:
                    norm_state = json.load(f)
                reward_manager.load_state_dict(norm_state)
                logger.debug(
                    "RewardNormalizer state restored from %s", norm_path
                )
            else:
                logger.warning(
                    "No reward_normalizer.json found in %s. "
                    "Normaliser statistics were not restored — "
                    "this may cause a distribution shift on resume.",
                    ckpt_dir,
                )

        metadata: dict[str, Any] = {}
        meta_path = ckpt_dir / self.METADATA_FILENAME
        if meta_path.exists():
            with open(meta_path) as f:
                metadata = json.load(f)

        logger.info("Checkpoint loaded from: %s", ckpt_dir)
        return agent, metadata

    # ------------------------------------------------------------------ #
    # Queries                                                              #
    # ------------------------------------------------------------------ #

    def has_checkpoints(self) -> bool:
        """Whether any step checkpoints exist."""
        return len(self._list_step_dirs()) > 0

    def latest_step(self) -> int | None:
        """Return the step number of the latest checkpoint, or None."""
        dirs = self._list_step_dirs()
        if not dirs:
            return None
        return self._parse_step(dirs[-1])

    def list_checkpoints(self) -> list[dict[str, Any]]:
        """Return a summary of all available checkpoints.

        Returns:
            List of dicts, each with keys: 'step', 'path', 'metadata'.
            Sorted by step ascending.
        """
        result = []
        for d in self._list_step_dirs():
            meta: dict[str, Any] = {}
            meta_path = d / self.METADATA_FILENAME
            if meta_path.exists():
                try:
                    with open(meta_path) as f:
                        meta = json.load(f)
                except (json.JSONDecodeError, OSError):
                    pass
            result.append({
                "step": self._parse_step(d),
                "path": str(d),
                "metadata": meta,
            })
        return result

    def _list_step_dirs(self) -> list[Path]:
        """List checkpoint directories sorted by step number."""
        dirs = [
            d
            for d in self.base_dir.iterdir()
            if d.is_dir() and d.name.startswith("step_")
        ]
        dirs.sort(key=self._parse_step)
        return dirs

    @staticmethod
    def _parse_step(path: Path) -> int:
        """Extract the step number from a checkpoint directory name."""
        try:
            return int(path.name.split("_", 1)[1])
        except (IndexError, ValueError):
            return 0

    def __repr__(self) -> str:
        n = len(self._list_step_dirs())
        return (
            f"Checkpointer(dir='{self.base_dir}', "
            f"n_checkpoints={n}, "
            f"max_to_keep={self.max_to_keep})"
        )
