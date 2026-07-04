"""
Unit tests for utils.running_stats.

Tests cover:
- Scalar Welford's algorithm (single updates, batch updates)
- Vector Chan's parallel algorithm
- Normalisation correctness
- Numerical stability
- State dict serialisation / deserialisation
- Reset behaviour
- Edge cases (zero variance, single sample warm-up)

Run with:
    pytest tests/test_running_stats.py -v
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from utils.running_stats import RunningMeanStd, ScalarRunningMeanStd


# ===========================================================================
# ScalarRunningMeanStd Tests
# ===========================================================================


class TestScalarRunningMeanStd:
    """Tests for the scalar Welford implementation."""

    def test_initial_state(self) -> None:
        """A fresh instance has zero count, zero mean, and std == sqrt(epsilon)."""
        rms = ScalarRunningMeanStd(epsilon=1e-8)
        assert rms.count == 0
        assert rms.mean == 0.0
        # With 0 samples, variance is 1.0 (warm-up default)
        assert rms.variance == 1.0
        assert rms.std == math.sqrt(1.0 + 1e-8)

    def test_single_update_count(self) -> None:
        """Count increments correctly."""
        rms = ScalarRunningMeanStd()
        rms.update(5.0)
        assert rms.count == 1
        rms.update(3.0)
        assert rms.count == 2

    def test_mean_two_values(self) -> None:
        """Mean of two values is their arithmetic average."""
        rms = ScalarRunningMeanStd()
        rms.update(2.0)
        rms.update(4.0)
        assert abs(rms.mean - 3.0) < 1e-10

    def test_variance_known_values(self) -> None:
        """Variance of [1, 2, 3, 4, 5] is 2.5 (sample variance, ddof=1)."""
        rms = ScalarRunningMeanStd()
        for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
            rms.update(v)
        expected_var = np.var([1, 2, 3, 4, 5], ddof=1)
        assert abs(rms.variance - expected_var) < 1e-10

    def test_many_updates_converge_to_true_stats(self) -> None:
        """After N updates from N(mu, sigma^2), running stats converge."""
        rng = np.random.default_rng(0)
        mu, sigma = 10.0, 3.0
        samples = rng.normal(mu, sigma, 10_000).tolist()

        rms = ScalarRunningMeanStd()
        for s in samples:
            rms.update(s)

        assert abs(rms.mean - mu) < 0.1, f"Mean off: {rms.mean}"
        assert abs(rms.std - math.sqrt(sigma**2 + 1e-8)) < 0.1, f"Std off: {rms.std}"

    def test_batch_update_matches_single_updates(self) -> None:
        """Batch update must produce identical statistics to individual updates."""
        values = [1.0, 3.0, 5.0, 7.0, 9.0]

        rms_single = ScalarRunningMeanStd()
        for v in values:
            rms_single.update(v)

        rms_batch = ScalarRunningMeanStd()
        rms_batch.update_batch(values)

        assert abs(rms_single.mean - rms_batch.mean) < 1e-10
        assert abs(rms_single.variance - rms_batch.variance) < 1e-10

    def test_empty_batch_no_op(self) -> None:
        """An empty batch update leaves state unchanged."""
        rms = ScalarRunningMeanStd()
        rms.update(5.0)
        before_count = rms.count
        rms.update_batch([])
        assert rms.count == before_count

    def test_normalize_after_warmup(self) -> None:
        """Normalised values should be approximately N(0, 1)."""
        rng = np.random.default_rng(42)
        samples = rng.normal(5.0, 2.0, 5_000).tolist()

        rms = ScalarRunningMeanStd(clip_range=None)
        for s in samples:
            rms.update(s)

        normalised = [rms.normalize(s) for s in samples]
        assert abs(np.mean(normalised)) < 0.05
        assert abs(np.std(normalised) - 1.0) < 0.05

    def test_normalize_with_clip(self) -> None:
        """Clipped values must be within [-clip, +clip]."""
        rms = ScalarRunningMeanStd(clip_range=3.0)
        for v in range(100):
            rms.update(float(v))

        # Extreme value
        result = rms.normalize(1000.0)
        assert result <= 3.0

        result = rms.normalize(-1000.0)
        assert result >= -3.0

    def test_denormalize_inverts_normalize(self) -> None:
        """denormalize(normalize(x)) ≈ x."""
        rms = ScalarRunningMeanStd(clip_range=None)
        for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
            rms.update(v)

        x = 3.0
        assert abs(rms.denormalize(rms.normalize(x)) - x) < 1e-8

    def test_state_dict_round_trip(self) -> None:
        """Saving and restoring state dict produces identical statistics."""
        rms = ScalarRunningMeanStd(clip_range=5.0)
        for v in [1.0, 2.0, 5.0, 8.0]:
            rms.update(v)

        state = rms.state_dict()

        rms2 = ScalarRunningMeanStd()
        rms2.load_state_dict(state)

        assert rms2.mean == rms.mean
        assert rms2.variance == rms.variance
        assert rms2.clip_range == rms.clip_range
        assert rms2.count == rms.count

    def test_reset(self) -> None:
        """Reset clears all accumulators."""
        rms = ScalarRunningMeanStd()
        for v in [1.0, 2.0, 3.0]:
            rms.update(v)

        rms.reset()
        assert rms.count == 0
        assert rms.mean == 0.0
        assert rms.variance == 1.0  # warm-up default

    def test_numerical_stability_large_values(self) -> None:
        """Algorithm must remain stable for values in the millions."""
        rms = ScalarRunningMeanStd(clip_range=None)
        values = [1e6 + i * 0.1 for i in range(1000)]
        for v in values:
            rms.update(v)
        expected_mean = np.mean(values)
        assert abs(rms.mean - expected_mean) < 1.0  # within 1 unit

    def test_variance_single_sample_returns_one(self) -> None:
        """With only 1 sample, variance must return the warm-up default (1.0)."""
        rms = ScalarRunningMeanStd()
        rms.update(42.0)
        assert rms.variance == 1.0


# ===========================================================================
# RunningMeanStd (Vector) Tests
# ===========================================================================


class TestRunningMeanStd:
    """Tests for the vector Welford + Chan implementation."""

    def test_initial_state(self) -> None:
        """Fresh instance has zero count and zero mean."""
        rms = RunningMeanStd(shape=(4,))
        assert rms.count == 0
        assert np.all(rms.mean == 0.0)

    def test_single_vector_update(self) -> None:
        """A single 1-d sample becomes the running mean."""
        rms = RunningMeanStd(shape=(3,))
        rms.update(np.array([1.0, 2.0, 3.0]))
        assert rms.count == 1
        np.testing.assert_allclose(rms.mean, [1.0, 2.0, 3.0])

    def test_batch_update_mean(self) -> None:
        """Batch update computes correct mean."""
        rms = RunningMeanStd(shape=(2,))
        batch = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        rms.update(batch)
        expected_mean = np.mean(batch, axis=0)
        np.testing.assert_allclose(rms.mean, expected_mean)

    def test_sequential_vs_batch(self) -> None:
        """Sequential and batch updates must converge to the same statistics."""
        data = np.random.default_rng(0).standard_normal((100, 5))

        rms_seq = RunningMeanStd(shape=(5,))
        for row in data:
            rms_seq.update(row)

        rms_batch = RunningMeanStd(shape=(5,))
        rms_batch.update(data)

        np.testing.assert_allclose(rms_seq.mean, rms_batch.mean, atol=1e-8)
        np.testing.assert_allclose(rms_seq.var, rms_batch.var, atol=1e-8)

    def test_normalize_shape_preserved(self) -> None:
        """Normalised array has the same shape as input."""
        rms = RunningMeanStd(shape=(6,))
        batch = np.ones((32, 6))
        rms.update(batch)
        result = rms.normalize(batch)
        assert result.shape == batch.shape

    def test_normalize_clip(self) -> None:
        """Normalised values must stay within [-clip, +clip]."""
        rms = RunningMeanStd(shape=(2,), clip_range=5.0)
        rms.update(np.array([[1.0, 2.0], [3.0, 4.0]]))
        extreme = np.array([1000.0, -1000.0])
        result = rms.normalize(extreme)
        assert np.all(result >= -5.0)
        assert np.all(result <= 5.0)

    def test_state_dict_round_trip(self) -> None:
        """State dict save/load preserves all statistics."""
        rms = RunningMeanStd(shape=(3,))
        rms.update(np.random.default_rng(1).standard_normal((50, 3)))

        state = rms.state_dict()
        rms2 = RunningMeanStd(shape=(3,))
        rms2.load_state_dict(state)

        np.testing.assert_array_equal(rms.mean, rms2.mean)
        np.testing.assert_array_equal(rms.var, rms2.var)
        assert rms.count == rms2.count

    def test_save_load_json(self, tmp_path: Path) -> None:
        """save() / load() round-trips correctly through JSON file."""
        rms = RunningMeanStd(shape=(4,))
        rms.update(np.arange(40, dtype=float).reshape(10, 4))

        path = str(tmp_path / "rms.json")
        rms.save(path)

        rms2 = RunningMeanStd(shape=(4,))
        rms2.load(path)

        np.testing.assert_allclose(rms.mean, rms2.mean)

    def test_reset(self) -> None:
        """Reset zeroes mean and M2, sets count to 0."""
        rms = RunningMeanStd(shape=(3,))
        rms.update(np.ones((10, 3)))
        rms.reset()
        assert rms.count == 0
        np.testing.assert_array_equal(rms.mean, np.zeros(3))

    def test_warm_up_variance(self) -> None:
        """With count < 2, var must return ones (prevents division issues)."""
        rms = RunningMeanStd(shape=(2,))
        rms.update(np.array([3.0, 7.0]))
        np.testing.assert_array_equal(rms.var, np.ones(2))
