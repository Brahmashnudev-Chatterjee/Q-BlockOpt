"""Statistical analysis utilities for independent seeded benchmark replications.

Methodology:
    Each independent benchmark run (distinct random seed) is treated as a
    single statistical replication unit. Individual transactions within the
    same run are NOT treated as independent observations.

    95% confidence intervals use the two-sided Student's t-distribution:
        CI_95 = mean +/- t_{0.975, n-1} * (s / sqrt(n))
    where ``s`` is the sample standard deviation (ddof=1) and ``n`` is the
    number of independent runs. For ``n < 2``, CI bounds are reported as ``None``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_METRICS = (
    "tps",
    "elapsed_s",
    "mean_latency_ms",
    "median_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms",
    "max_latency_ms",
    "mean_mempool_wait_ms",
    "mean_validation_us",
    "mean_sig_verify_us",
    "mean_execution_us",
    "mean_block_create_us",
    "cpu_time_s",
    "cpu_utilisation_pct",
    "peak_memory_mb",
    "success_rate_pct",
    "rejection_rate_pct",
)


def summarize_series(values: list[float] | np.ndarray, confidence: float = 0.95) -> dict[str, Any]:
    """Compute descriptive statistics and Student's t confidence interval for one metric."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n_runs": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "ci95_low": None,
            "ci95_high": None,
            "ci95_half_width": None,
            "cv_pct": None,
        }

    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))

    if n >= 2:
        std_val = float(np.std(arr, ddof=1))
        se = std_val / float(np.sqrt(n))
        t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
        half_width = t_crit * se
        ci_low = mean_val - half_width
        ci_high = mean_val + half_width
        cv_pct = (std_val / abs(mean_val) * 100.0) if mean_val != 0.0 else 0.0
    else:
        std_val = 0.0
        half_width = None
        ci_low = None
        ci_high = None
        cv_pct = None

    return {
        "n_runs": n,
        "mean": round(mean_val, 6),
        "median": round(median_val, 6),
        "std": round(std_val, 6),
        "min": round(min_val, 6),
        "max": round(max_val, 6),
        "ci95_low": round(ci_low, 6) if ci_low is not None else None,
        "ci95_high": round(ci_high, 6) if ci_high is not None else None,
        "ci95_half_width": round(half_width, 6) if half_width is not None else None,
        "cv_pct": round(cv_pct, 4) if cv_pct is not None else None,
    }


def aggregate_benchmark_dataframe(
    raw_df: pd.DataFrame,
    group_cols: list[str] | None = None,
    metrics: tuple[str, ...] = DEFAULT_METRICS,
) -> pd.DataFrame:
    """Aggregate raw independent run results into a summary DataFrame with 95% CIs."""
    if group_cols is None:
        group_cols = [
            "experiment_suite",
            "benchmark_mode",
            "workload_profile",
            "num_transactions",
            "block_capacity",
            "arrival_pattern",
            "arrival_rate_tps",
        ]
    present_groups = [c for c in group_cols if c in raw_df.columns]
    present_metrics = [m for m in metrics if m in raw_df.columns]

    rows: list[dict[str, Any]] = []
    for key_vals, group_df in raw_df.groupby(present_groups, dropna=False, sort=True):
        if not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        row: dict[str, Any] = dict(zip(present_groups, key_vals))
        row["n_runs"] = int(len(group_df))
        if "integrity_ok" in group_df.columns:
            row["all_integrity_ok"] = bool(group_df["integrity_ok"].all())
        if "supply_conserved" in group_df.columns:
            row["all_supply_conserved"] = bool(group_df["supply_conserved"].all())
        for metric in present_metrics:
            stats_dict = summarize_series(group_df[metric].to_numpy(dtype=float))
            for k, v in stats_dict.items():
                if k == "n_runs":
                    continue
                row[f"{metric}_{k}"] = v
        rows.append(row)

    return pd.DataFrame(rows)
