"""Paired run-level statistical comparison for Group G1 vs Group G2.

Methodology:
    Only matched experimental pairs sharing identical
    ``(experiment_suite, workload_profile, num_transactions, capacity, seed, dataset_hash)``
    are compared. Independent seeded runs (n=5) are the statistical replication
    units; individual transactions are NEVER treated as independent observations.

    With n=5 paired runs, Student's t-test p-values are strictly exploratory and
    must NOT be interpreted as conclusive statistical significance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _paired_ci_and_p(diffs: np.ndarray, confidence: float = 0.95) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n_pairs": 0,
            "mean_diff": None,
            "std_diff": None,
            "ci95_low": None,
            "ci95_high": None,
            "exploratory_p_value": None,
        }
    mean_d = float(np.mean(arr))
    if n < 2:
        return {
            "n_pairs": n,
            "mean_diff": round(mean_d, 6),
            "std_diff": None,
            "ci95_low": None,
            "ci95_high": None,
            "exploratory_p_value": None,
        }
    std_d = float(np.std(arr, ddof=1))
    se = std_d / float(np.sqrt(n))
    t_crit = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
    hw = t_crit * se
    if std_d == 0.0:
        p_val = 1.0 if mean_d == 0.0 else 0.0
    else:
        _, p_val_raw = stats.ttest_1samp(arr, popmean=0.0)
        p_val = float(p_val_raw)
    return {
        "n_pairs": n,
        "mean_diff": round(mean_d, 6),
        "std_diff": round(std_d, 6),
        "ci95_low": round(mean_d - hw, 6),
        "ci95_high": round(mean_d + hw, 6),
        "exploratory_p_value": round(p_val, 6),
    }


def compute_paired_comparison(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute paired G1-vs-G2 metrics strictly across matched workload hashes."""
    g1_df = raw_df[
        (raw_df["group"] == "G1")
        & (raw_df["experiment_suite"].isin(["exp_a_volume_scaling", "exp_b_capacity_sensitivity", "exp_c_workload_sensitivity"]))
    ].copy()
    g2_df = raw_df[
        (raw_df["group"] == "G2")
        & (raw_df["experiment_suite"].isin(["exp_a_volume_scaling", "exp_b_capacity_sensitivity", "exp_c_workload_sensitivity"]))
    ].copy()

    if g1_df.empty or g2_df.empty:
        return pd.DataFrame()

    merge_keys = [
        "experiment_suite",
        "workload_profile",
        "num_transactions",
        "capacity",
        "seed",
        "dataset_hash",
    ]
    merged = pd.merge(
        g1_df,
        g2_df,
        on=merge_keys,
        suffixes=("_g1", "_g2"),
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame()

    group_cols = ["experiment_suite", "workload_profile", "num_transactions", "capacity"]
    rows: list[dict[str, Any]] = []
    for key_vals, grp in merged.groupby(group_cols, sort=True):
        suite, profile, n_tx, cap = key_vals
        tps_g1 = grp["tps_g1"].to_numpy(dtype=float)
        tps_g2 = grp["tps_g2"].to_numpy(dtype=float)
        elapsed_g1 = grp["elapsed_s_g1"].to_numpy(dtype=float)
        elapsed_g2 = grp["elapsed_s_g2"].to_numpy(dtype=float)
        lat_g1 = grp["mean_exec_latency_ms_g1"].to_numpy(dtype=float)
        lat_g2 = grp["mean_exec_latency_ms_g2"].to_numpy(dtype=float)
        settle_ops_g1 = grp["l1_settlement_records_g1"].to_numpy(dtype=float)
        settle_ops_g2 = grp["l1_settlement_records_g2"].to_numpy(dtype=float)
        data_orig = grp["uncompressed_bytes_g2"].to_numpy(dtype=float)
        data_l1_g2 = grp["l1_submitted_bytes_g2"].to_numpy(dtype=float)
        cpu_g1 = grp["cpu_utilisation_pct_g1"].to_numpy(dtype=float)
        cpu_g2 = grp["cpu_utilisation_pct_g2"].to_numpy(dtype=float)
        mem_g1 = grp["peak_memory_mb_g1"].to_numpy(dtype=float)
        mem_g2 = grp["peak_memory_mb_g2"].to_numpy(dtype=float)

        tps_diff = tps_g2 - tps_g1
        tps_impr_pct = ((tps_g2 - tps_g1) / np.maximum(1e-9, tps_g1)) * 100.0
        speedup = elapsed_g1 / np.maximum(1e-9, elapsed_g2)
        lat_diff = lat_g2 - lat_g1
        settle_red_pct = ((settle_ops_g1 - settle_ops_g2) / np.maximum(1e-9, settle_ops_g1)) * 100.0
        data_red_pct = ((data_orig - data_l1_g2) / np.maximum(1e-9, data_orig)) * 100.0

        tps_stats = _paired_ci_and_p(tps_diff)
        pct_stats = _paired_ci_and_p(tps_impr_pct)
        spd_stats = _paired_ci_and_p(speedup)
        lat_stats = _paired_ci_and_p(lat_diff)

        rows.append(
            {
                "experiment_suite": suite,
                "workload_profile": profile,
                "num_transactions": int(n_tx),
                "capacity": int(cap),
                "n_pairs": int(len(grp)),
                "all_states_equal": bool(grp["state_root_g1"].eq(grp["state_root_g2"]).all()),
                "g1_tps_mean": round(float(np.mean(tps_g1)), 3),
                "g2_tps_mean": round(float(np.mean(tps_g2)), 3),
                "tps_diff_mean": tps_stats["mean_diff"],
                "tps_diff_ci95_low": tps_stats["ci95_low"],
                "tps_diff_ci95_high": tps_stats["ci95_high"],
                "tps_diff_exploratory_p": tps_stats["exploratory_p_value"],
                "tps_improvement_pct_mean": pct_stats["mean_diff"],
                "tps_improvement_pct_ci95_low": pct_stats["ci95_low"],
                "tps_improvement_pct_ci95_high": pct_stats["ci95_high"],
                "speedup_mean": spd_stats["mean_diff"],
                "speedup_ci95_low": spd_stats["ci95_low"],
                "speedup_ci95_high": spd_stats["ci95_high"],
                "g1_exec_latency_ms_mean": round(float(np.mean(lat_g1)), 4),
                "g2_exec_latency_ms_mean": round(float(np.mean(lat_g2)), 4),
                "exec_latency_diff_ms_mean": lat_stats["mean_diff"],
                "g1_l1_settlement_ops_mean": round(float(np.mean(settle_ops_g1)), 2),
                "g2_l1_settlement_ops_mean": round(float(np.mean(settle_ops_g2)), 2),
                "settlement_op_reduction_pct": round(float(np.mean(settle_red_pct)), 3),
                "g2_uncompressed_bytes_mean": round(float(np.mean(data_orig)), 1),
                "g2_l1_submitted_bytes_mean": round(float(np.mean(data_l1_g2)), 1),
                "data_size_reduction_pct": round(float(np.mean(data_red_pct)), 3),
                "cpu_overhead_pct_diff": round(float(np.mean(cpu_g2 - cpu_g1)), 3),
                "memory_overhead_mb_diff": round(float(np.mean(mem_g2 - mem_g1)), 3),
                "small_sample_note": "Exploratory only (n=5 paired runs)" if len(grp) <= 5 else "",
            }
        )

    return pd.DataFrame(rows)
