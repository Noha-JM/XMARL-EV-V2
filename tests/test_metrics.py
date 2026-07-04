"""
Unit tests for utils.metrics.

Tests cover:
- EpisodeMetrics construction and serialisation
- MetricsAccumulator recording and summary statistics
- Windowed statistics behaviour
- Component-level reward tracking
- DataFrame export
- Reset behaviour
- Edge cases (empty accumulator)

Run with:
    pytest tests/test_metrics.py -v
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from utils.metrics import EpisodeMetrics, MetricsAccumulator


# ---------------------------------------------------------------------------
# Helper factory
# ---------------------------------------------------------------------------


def make_episode(
    episode_id: int = 0,
    total_return: float = -10.0,
    episode_length: int = 96,
    reward_components: dict | None = None,
    mean_soh: float = 0.95,
    soh_loss: float = 0.005,
    ev_satisfaction_rate: float = 0.9,
    pv_utilisation_rate: float = 0.7,
    peak_violations: int = 2,
) -> EpisodeMetrics:
    if reward_components is None:
        reward_components = {
            "cost": -5.0,
            "v2g": 1.0,
            "renewable": 2.0,
            "degradation": -3.0,
            "peak": -1.0,
            "waiting": -0.5,
            "completion": 1.5,
        }
    return EpisodeMetrics(
        episode_id=episode_id,
        total_return=total_return,
        episode_length=episode_length,
        reward_components=reward_components,
        mean_soh=mean_soh,
        soh_loss=soh_loss,
        ev_satisfaction_rate=ev_satisfaction_rate,
        pv_utilisation_rate=pv_utilisation_rate,
        peak_violations=peak_violations,
    )


# ===========================================================================
# EpisodeMetrics Tests
# ===========================================================================


class TestEpisodeMetrics:
    def test_construction(self) -> None:
        ep = make_episode(episode_id=5, total_return=-20.0)
        assert ep.episode_id == 5
        assert ep.total_return == -20.0

    def test_default_timestamp_is_recent(self) -> None:
        before = time.time()
        ep = make_episode()
        after = time.time()
        assert before <= ep.timestamp <= after

    def test_to_dict_returns_dict(self) -> None:
        ep = make_episode()
        d = ep.to_dict()
        assert isinstance(d, dict)
        assert "episode_id" in d
        assert "total_return" in d
        assert "reward_components" in d


# ===========================================================================
# MetricsAccumulator Tests
# ===========================================================================


class TestMetricsAccumulator:
    def test_initial_state_empty(self) -> None:
        acc = MetricsAccumulator()
        assert len(acc) == 0
        assert acc.get_latest() is None
        assert acc.get_summary() == {}

    def test_invalid_window_size(self) -> None:
        with pytest.raises(ValueError):
            MetricsAccumulator(window_size=0)
        with pytest.raises(ValueError):
            MetricsAccumulator(window_size=-1)

    def test_record_increases_count(self) -> None:
        acc = MetricsAccumulator()
        acc.record_episode(make_episode(episode_id=0))
        assert len(acc) == 1
        acc.record_episode(make_episode(episode_id=1))
        assert len(acc) == 2

    def test_get_latest_returns_last(self) -> None:
        acc = MetricsAccumulator()
        acc.record_episode(make_episode(episode_id=0, total_return=-5.0))
        acc.record_episode(make_episode(episode_id=1, total_return=-10.0))
        assert acc.get_latest().episode_id == 1
        assert acc.get_latest().total_return == -10.0

    def test_get_episode_by_id(self) -> None:
        acc = MetricsAccumulator()
        for i in range(5):
            acc.record_episode(make_episode(episode_id=i, total_return=float(-i)))
        ep = acc.get_episode(3)
        assert ep is not None
        assert ep.episode_id == 3

    def test_get_episode_not_found(self) -> None:
        acc = MetricsAccumulator()
        acc.record_episode(make_episode(episode_id=0))
        assert acc.get_episode(999) is None

    def test_get_summary_mean_return(self) -> None:
        acc = MetricsAccumulator()
        returns = [-10.0, -20.0, -30.0]
        for i, r in enumerate(returns):
            acc.record_episode(make_episode(episode_id=i, total_return=r))
        summary = acc.get_summary()
        assert abs(summary["mean_return"] - np.mean(returns)) < 1e-8

    def test_get_summary_includes_components(self) -> None:
        acc = MetricsAccumulator()
        acc.record_episode(make_episode())
        summary = acc.get_summary()
        assert "reward_components" in summary
        assert "cost" in summary["reward_components"]
        assert "degradation" in summary["reward_components"]

    def test_windowed_stats_respect_window_size(self) -> None:
        """Mean return should only consider last ``window_size`` episodes."""
        acc = MetricsAccumulator(window_size=3)
        # Fill with returns of 0
        for i in range(10):
            acc.record_episode(make_episode(episode_id=i, total_return=0.0))
        # Now add 3 high-return episodes inside the window
        for i in range(10, 13):
            acc.record_episode(make_episode(episode_id=i, total_return=100.0))

        summary = acc.get_summary()
        assert summary["mean_return"] == 100.0  # Only last 3 episodes counted

    def test_get_returns_all(self) -> None:
        acc = MetricsAccumulator()
        for i in range(5):
            acc.record_episode(make_episode(episode_id=i, total_return=float(i)))
        returns = acc.get_returns()
        assert returns == [0.0, 1.0, 2.0, 3.0, 4.0]

    def test_get_returns_last_n(self) -> None:
        acc = MetricsAccumulator()
        for i in range(10):
            acc.record_episode(make_episode(episode_id=i, total_return=float(i)))
        returns = acc.get_returns(last_n=3)
        assert returns == [7.0, 8.0, 9.0]

    def test_best_return(self) -> None:
        acc = MetricsAccumulator()
        for ret in [-10.0, -2.0, -5.0]:
            acc.record_episode(make_episode(total_return=ret))
        assert acc.best_return() == -2.0

    def test_best_return_empty(self) -> None:
        acc = MetricsAccumulator()
        assert acc.best_return() is None

    def test_reset_clears_all(self) -> None:
        acc = MetricsAccumulator()
        for i in range(5):
            acc.record_episode(make_episode(episode_id=i))
        acc.reset()
        assert len(acc) == 0
        assert acc.get_latest() is None
        assert acc.get_summary() == {}

    def test_to_dataframe(self) -> None:
        pytest.importorskip("pandas")
        acc = MetricsAccumulator()
        for i in range(5):
            acc.record_episode(make_episode(episode_id=i))
        df = acc.to_dataframe()
        assert len(df) == 5
        assert "total_return" in df.columns
        assert "reward_cost" in df.columns
        assert "reward_degradation" in df.columns

    def test_repr(self) -> None:
        acc = MetricsAccumulator(window_size=50)
        rep = repr(acc)
        assert "MetricsAccumulator" in rep
        assert "50" in rep
