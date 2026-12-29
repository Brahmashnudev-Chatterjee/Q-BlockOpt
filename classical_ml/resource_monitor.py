"""CPU, RSS memory, and latency profiling helpers for classical ML benchmarking."""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import psutil


def measure_fit_resources(estimator: object, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Measure wall-clock time, process CPU time, absolute peak RSS, and incremental RSS."""
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024 * 1024)
    cpu_before = proc.cpu_times()
    t0 = time.perf_counter_ns()
    estimator.fit(X, y)  # type: ignore[union-attr]
    wall_s = (time.perf_counter_ns() - t0) / 1e9
    cpu_after = proc.cpu_times()
    rss_after = proc.memory_info().rss / (1024 * 1024)
    cpu_s = (cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system)
    return {
        "train_wall_s": round(float(wall_s), 6),
        "train_cpu_s": round(float(cpu_s), 6),
        "rss_before_mb": round(float(rss_before), 3),
        "peak_rss_mb": round(float(max(rss_before, rss_after)), 3),
        "incremental_rss_mb": round(float(max(0.0, rss_after - rss_before)), 3),
    }


def measure_inference_latency(
    pipeline: object,
    X_batch: np.ndarray,
    warmup: int = 5,
    single_repeats: int = 100,
    batch_repeats: int = 20,
) -> dict[str, Any]:
    """Measure preprocessing-inclusive AND estimator-only inference latency (ms)."""
    x1 = X_batch[:1]
    # Warm-up calls excluded from timing
    for _ in range(warmup):
        pipeline.predict(x1)  # type: ignore[union-attr]
        pipeline.predict(X_batch)  # type: ignore[union-attr]

    # Single-observation pipeline-inclusive latency
    s_times_ms = []
    for _ in range(single_repeats):
        t0 = time.perf_counter_ns()
        pipeline.predict(x1)  # type: ignore[union-attr]
        s_times_ms.append((time.perf_counter_ns() - t0) / 1e6)

    # Batch pipeline-inclusive latency
    b_times_ms = []
    for _ in range(batch_repeats):
        t0 = time.perf_counter_ns()
        pipeline.predict(X_batch)  # type: ignore[union-attr]
        b_times_ms.append((time.perf_counter_ns() - t0) / 1e6)

    # Estimator-only latency (pre-transform outside timed loop)
    est_only_single_ms: list[float] = []
    if hasattr(pipeline, "named_steps") and "preprocess" in pipeline.named_steps and "model" in pipeline.named_steps:  # type: ignore[union-attr]
        pre = pipeline.named_steps["preprocess"]  # type: ignore[union-attr]
        est = pipeline.named_steps["model"]  # type: ignore[union-attr]
        x1_t = pre.transform(x1)
        for _ in range(warmup):
            est.predict(x1_t)
        for _ in range(single_repeats):
            t0 = time.perf_counter_ns()
            est.predict(x1_t)
            est_only_single_ms.append((time.perf_counter_ns() - t0) / 1e6)

    batch_med_ms = float(np.median(b_times_ms))
    throughput = float(len(X_batch) / max(1e-9, batch_med_ms / 1000.0))
    return {
        "single_latency_median_ms": round(float(np.median(s_times_ms)), 5),
        "single_latency_p95_ms": round(float(np.percentile(s_times_ms, 95)), 5),
        "estimator_only_median_ms": round(float(np.median(est_only_single_ms)), 5) if est_only_single_ms else None,
        "estimator_only_p95_ms": round(float(np.percentile(est_only_single_ms, 95)), 5) if est_only_single_ms else None,
        "batch_latency_median_ms": round(batch_med_ms, 4),
        "batch_latency_p95_ms": round(float(np.percentile(b_times_ms, 95)), 4),
        "batch_size": int(len(X_batch)),
        "pred_throughput_per_s": round(throughput, 1),
    }
