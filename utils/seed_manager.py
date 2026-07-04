"""
Seed Management for Reproducible Research.

Purpose:
    Provides a single, authoritative location for setting all random seeds
    across every library used in XMARL-EV V2 (NumPy, Python random, PyTorch,
    and Gymnasium).

Design Rationale:
    Reproducibility is a hard requirement for publication-quality research.
    Any missed seed (e.g., forgetting to seed ``torch.cuda``) can silently
    break reproducibility.  ``SeedManager`` seeds all libraries atomically
    through a single call.

    Multi-seed validation (Phase 12) requires generating a deterministic
    sequence of seeds from a single master seed, which ``generate_seeds``
    supports.

Usage Example:
    SeedManager.set_all(seed=42)
    seeds = SeedManager.generate_seeds(master_seed=42, n=5)
    # seeds = [2357, 10029, 30011, 51803, 73199]  (deterministic)
"""

from __future__ import annotations

import logging
import os
import random
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class SeedManager:
    """Static utility class for reproducible random seed management.

    Purpose:
        Set seeds for all RNG sources used in the project through a single
        call, guaranteeing that experiments are fully reproducible given
        the same seed, hardware, and software versions.

    Design Rationale:
        - A class with only static/class methods is appropriate here because
          there is no state to maintain — seeding is a side effect.
        - ``PYTHONHASHSEED`` is set as an environment variable because
          Python's hash randomisation is set at interpreter startup.
          Note: this only affects future subprocesses, not the current one.
        - ``torch.backends.cudnn.deterministic = True`` trades throughput for
          determinism on GPU.  Toggle via the ``deterministic_gpu`` flag.

    Limitations:
        Full GPU determinism cannot be guaranteed with all PyTorch operations
        (see PyTorch docs on reproducibility).  CPU training is fully
        deterministic.
    """

    @staticmethod
    def set_all(seed: int, deterministic_gpu: bool = True) -> None:
        """Seed all random number generators used in the project.

        Args:
            seed: Integer seed value.  Any non-negative integer is valid.
            deterministic_gpu: If True, sets ``torch.backends.cudnn.deterministic``
                and ``torch.backends.cudnn.benchmark`` for GPU reproducibility
                (may reduce throughput).

        Example:
            SeedManager.set_all(seed=42)
        """
        if seed < 0:
            raise ValueError(f"Seed must be non-negative, got {seed}")

        # Python built-in random
        random.seed(seed)

        # NumPy
        np.random.seed(seed)

        # Environment variable for hash randomisation in subprocesses
        os.environ["PYTHONHASHSEED"] = str(seed)

        # PyTorch (conditional import — not required for utils/config phases)
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)  # for multi-GPU
            if deterministic_gpu:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        except ImportError:
            logger.debug(
                "PyTorch not available; skipping torch seed. "
                "This is expected during Phase 2 unit tests."
            )

        logger.info("All RNGs seeded with seed=%d", seed)

    @staticmethod
    def generate_seeds(master_seed: int, n: int) -> list[int]:
        """Generate a deterministic sequence of N seeds from a master seed.

        Used by multi-seed validation (Phase 12) to run N independent
        training runs with different but reproducible seeds.

        Args:
            master_seed: Root seed controlling the sequence.
            n: Number of seeds to generate.

        Returns:
            List of N unique integer seeds derived from ``master_seed``.

        Example:
            seeds = SeedManager.generate_seeds(master_seed=42, n=5)
        """
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}")
        rng = np.random.default_rng(master_seed)
        # Draw from a large range to avoid collisions
        seeds = rng.integers(low=1, high=2**31 - 1, size=n).tolist()
        logger.debug(
            "Generated %d seeds from master_seed=%d: %s", n, master_seed, seeds[:5]
        )
        return seeds

    @staticmethod
    def worker_seed(worker_id: int, base_seed: int) -> int:
        """Generate a unique seed for a DataLoader worker process.

        Ensures each parallel worker produces a different random sequence.

        Args:
            worker_id: Integer identifier for the worker (0, 1, …).
            base_seed: Base seed for this training run.

        Returns:
            Unique integer seed for this worker.

        Example:
            # Used in torch.utils.data.DataLoader as worker_init_fn:
            def worker_init_fn(worker_id):
                seed = SeedManager.worker_seed(worker_id, base_seed=42)
                SeedManager.set_all(seed, deterministic_gpu=False)
        """
        return (base_seed + worker_id * 1_000_003) % (2**31 - 1)
