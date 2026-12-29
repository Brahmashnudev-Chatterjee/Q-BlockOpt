"""Tests for non-overlapping observation-window pairing and horizon truncation."""

from __future__ import annotations

from data_pipeline.observation_logger import build_non_overlapping_windows


def _make_steps(n: int, window_s: float = 1.0) -> list[dict]:
    return [
        {
            "window_id": i,
            "t_start_s": i * window_s,
            "t_end_s": (i + 1) * window_s,
            "mempool_size": 10 * (i + 1),
            "mean_wait_ms": 5.0 + i,
        }
        for i in range(n)
    ]


def test_build_non_overlapping_windows_excludes_trailing_incomplete() -> None:
    paired, excluded = build_non_overlapping_windows(_make_steps(5), window_s=1.0, horizon_s=1.0)
    assert len(paired) == 4
    assert excluded == 1
    assert paired[0]["prediction_time_s"] == 1.0
    assert paired[0]["target_horizon_start_s"] == 1.0
    assert paired[0]["target_horizon_end_s"] == 2.0
    assert paired[0]["future_queue_growth"] == 10.0
    assert paired[0]["future_wait_time_ms"] == 6.0


def test_build_non_overlapping_windows_empty_and_larger_horizon() -> None:
    assert build_non_overlapping_windows([]) == ([], 0)
    paired, excluded = build_non_overlapping_windows(_make_steps(6, window_s=1.0), window_s=1.0, horizon_s=2.0)
    assert len(paired) == 4
    assert excluded == 2
    # Future steps for window 0 are windows 1 & 2 -> mean wait = (6+7)/2 = 6.5
    assert paired[0]["future_wait_time_ms"] == 6.5
    # Window 0 mempool=10, window 2 mempool=30 -> growth = 20
    assert paired[0]["future_queue_growth"] == 20.0
