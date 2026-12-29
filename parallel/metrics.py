"""Parallel execution metrics, speedup, efficiency, and Amdahl Law calculations."""

from __future__ import annotations

from typing import Any


def compute_speedup(t_seq: float, t_par: float) -> float | None:
    """Compute speedup ``S(p) = T(1) / T(p)``."""
    if t_seq is None or t_par is None or t_par <= 0:
        return None
    return t_seq / t_par


def compute_efficiency(speedup: float | None, workers: int) -> float | None:
    """Compute parallel efficiency ``E(p) = S(p) / p``."""
    if speedup is None or workers <= 0:
        return None
    return speedup / float(workers)


def amdahl_speedup(parallel_fraction: float, workers: int) -> float:
    """Compute Amdahl's Law theoretical speedup ``1 / ((1 - f) + f / p)``."""
    f = max(0.0, min(1.0, float(parallel_fraction)))
    p = max(1, int(workers))
    return 1.0 / ((1.0 - f) + (f / float(p)))


def estimate_parallel_fraction(parallelizable_ms: float, total_ms: float) -> float:
    """Estimate end-to-end parallelisable fraction ``f`` from measured stage timings."""
    if total_ms <= 0:
        return 0.0
    return max(0.0, min(1.0, parallelizable_ms / total_ms))


def format_parallel_summary(raw_metrics: dict[str, Any]) -> dict[str, Any]:
    """Preserve None/null semantics for unavailable parallel metrics."""
    return {k: v for k, v in raw_metrics.items()}
