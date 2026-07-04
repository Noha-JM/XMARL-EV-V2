"""
Unit tests for utils.seed_manager.

Tests cover:
- Seeding all RNG sources atomically
- Reproducibility (same seed → identical random sequences)
- Seed generation from a master seed
- Worker seed generation
- Edge cases (negative seed)

Run with:
    pytest tests/test_seed_manager.py -v
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from utils.seed_manager import SeedManager


class TestSeedManager:
    """Tests for SeedManager."""

    def test_set_all_runs_without_error(self) -> None:
        """set_all() should complete without raising an exception."""
        SeedManager.set_all(seed=42)

    def test_negative_seed_raises(self) -> None:
        """Negative seeds must raise ValueError."""
        with pytest.raises(ValueError, match="non-negative"):
            SeedManager.set_all(seed=-1)

    def test_numpy_reproducibility(self) -> None:
        """Same seed produces identical NumPy random sequences."""
        SeedManager.set_all(seed=0)
        seq_a = np.random.rand(10).tolist()

        SeedManager.set_all(seed=0)
        seq_b = np.random.rand(10).tolist()

        assert seq_a == seq_b

    def test_python_random_reproducibility(self) -> None:
        """Same seed produces identical Python random sequences."""
        SeedManager.set_all(seed=123)
        seq_a = [random.random() for _ in range(10)]

        SeedManager.set_all(seed=123)
        seq_b = [random.random() for _ in range(10)]

        assert seq_a == seq_b

    def test_different_seeds_different_sequences(self) -> None:
        """Different seeds must produce different NumPy sequences."""
        SeedManager.set_all(seed=1)
        seq_a = np.random.rand(10).tolist()

        SeedManager.set_all(seed=2)
        seq_b = np.random.rand(10).tolist()

        assert seq_a != seq_b

    def test_generate_seeds_returns_correct_count(self) -> None:
        """generate_seeds() returns exactly N seeds."""
        seeds = SeedManager.generate_seeds(master_seed=42, n=5)
        assert len(seeds) == 5

    def test_generate_seeds_deterministic(self) -> None:
        """generate_seeds() with same master_seed always returns same list."""
        seeds_a = SeedManager.generate_seeds(master_seed=99, n=10)
        seeds_b = SeedManager.generate_seeds(master_seed=99, n=10)
        assert seeds_a == seeds_b

    def test_generate_seeds_differ_for_different_master(self) -> None:
        """Different master seeds produce different seed sequences."""
        seeds_a = SeedManager.generate_seeds(master_seed=1, n=5)
        seeds_b = SeedManager.generate_seeds(master_seed=2, n=5)
        assert seeds_a != seeds_b

    def test_generate_seeds_all_positive(self) -> None:
        """All generated seeds must be positive integers."""
        seeds = SeedManager.generate_seeds(master_seed=42, n=20)
        assert all(s > 0 for s in seeds)

    def test_generate_seeds_invalid_n(self) -> None:
        """Non-positive n must raise ValueError."""
        with pytest.raises(ValueError):
            SeedManager.generate_seeds(master_seed=42, n=0)
        with pytest.raises(ValueError):
            SeedManager.generate_seeds(master_seed=42, n=-1)

    def test_worker_seed_deterministic(self) -> None:
        """Same worker_id and base_seed always produce the same seed."""
        s1 = SeedManager.worker_seed(worker_id=0, base_seed=42)
        s2 = SeedManager.worker_seed(worker_id=0, base_seed=42)
        assert s1 == s2

    def test_worker_seed_unique_per_worker(self) -> None:
        """Different worker IDs must produce different seeds."""
        seeds = [SeedManager.worker_seed(i, base_seed=42) for i in range(5)]
        assert len(set(seeds)) == 5  # all unique

    def test_worker_seed_non_negative(self) -> None:
        """Worker seeds must be non-negative."""
        for worker_id in range(8):
            s = SeedManager.worker_seed(worker_id, base_seed=42)
            assert s >= 0
