"""Statistical analysis, speedup, efficiency, and Amdahl evaluation for Phase 3."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from parallel.metrics import amdahl_speedup, compute_efficiency, compute_speedup


def _ci95_and_p(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"mean": None, "std": None, "ci95_low": None, "ci95_high": None, "p_val": None}
    m = float(np.mean(arr))
    if n < 2:
        return {"mean": round(m, 6), "std": None, "ci95_low": None, "ci95_high": None, "p_val": None}
    s = float(np.std(arr, ddof=1))
    hw = float(stats.t.ppf(0.975, df=n - 1)) * (s / float(np.sqrt(n)))
    p = 1.0 if s == 0.0 and m == 0.0 else (0.0 if s == 0.0 else float(stats.ttest_1samp(arr, 0.0)[1]))
    return {
        "mean": round(m, 6),
        "std": round(s, 6),
        "ci95_low": round(m - hw, 6),
        "ci95_high": round(m + hw, 6),
        "p_val": round(p, 6),
    }


def compute_worker_scaling_summary(worker_raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute S(p)=T(1)/T(p), E(p)=S(p)/p, and Amdahl theoretical speedup."""
    if worker_raw_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for backend, b_df in worker_raw_df.groupby("backend", sort=True):
        base_1 = b_df[b_df["workers"] == 1]
        if base_1.empty:
            continue
        t1_mean = float(base_1["elapsed_s"].mean())
        # Estimate f from measured sequential (workers=1) end-to-end breakdown!
        sig_ms_1 = float(base_1["total_sig_verify_ms"].mean())
        tot_ms_1 = max(1e-9, t1_mean * 1000.0)
        f_est = max(0.0, min(1.0, sig_ms_1 / tot_ms_1))

        for workers, w_df in b_df.groupby("workers", sort=True):
            p = int(workers)
            tp_mean = float(w_df["elapsed_s"].mean())
            spd = compute_speedup(t1_mean, tp_mean)
            eff = compute_efficiency(spd, p)
            amd = amdahl_speedup(f_est, p)
            tps_stats = _ci95_and_p(w_df["tps"].to_numpy(dtype=float))
            rows.append({
                "backend": backend,
                "workers": p,
                "is_oversubscribed": bool(p > 4),
                "n_runs": int(len(w_df)),
                "tps_mean": tps_stats["mean"],
                "tps_std": tps_stats["std"],
                "tps_ci95_low": tps_stats["ci95_low"],
                "tps_ci95_high": tps_stats["ci95_high"],
                "elapsed_s_mean": round(tp_mean, 6),
                "measured_speedup": round(spd, 4) if spd is not None else None,
                "parallel_efficiency": round(eff, 4) if eff is not None else None,
                "estimated_parallel_fraction_f": round(f_est, 4),
                "amdahl_theoretical_speedup": round(amd, 4),
                "parent_cpu_s_mean": round(float(w_df["parent_cpu_s"].mean()), 4) if "parent_cpu_s" in w_df else None,
                "aggregate_cpu_s_mean": round(float(w_df["aggregate_cpu_s"].mean()), 4) if "aggregate_cpu_s" in w_df else None,
                "peak_parent_rss_mb_mean": round(float(w_df["peak_parent_rss_mb"].mean()), 2) if "peak_parent_rss_mb" in w_df else None,
                "peak_child_rss_sum_mb_mean": round(float(w_df["peak_child_rss_sum_mb"].mean()), 2) if "peak_child_rss_sum_mb" in w_df else None,
            })
    return pd.DataFrame(rows)


def compute_paired_group_comparisons(raw_df: pd.DataFrame, baseline_group: str = "G1") -> pd.DataFrame:
    """Compute paired comparisons of G2, G3, and G2_G3 against G1 on identical hashes."""
    sub = raw_df[raw_df["experiment_suite"].isin(["exp_a_volume_scaling", "exp_g_l2_parallel_interaction"])]
    if sub.empty:
        return pd.DataFrame()
    base = sub[sub["group"] == baseline_group]
    if base.empty:
        return pd.DataFrame()

    keys = ["experiment_suite", "workload_profile", "num_transactions", "capacity", "seed", "dataset_hash"]
    rows: list[dict[str, Any]] = []
    for target in sorted(sub["group"].unique()):
        if target == baseline_group:
            continue
        tgt = sub[sub["group"] == target]
        merged = pd.merge(base, tgt, on=keys, suffixes=("_base", "_tgt"), how="inner")
        if merged.empty:
            continue
        for kvals, grp in merged.groupby(["experiment_suite", "workload_profile", "num_transactions", "capacity"], sort=True):
            suite, prof, n_tx, cap = kvals
            tps_b = grp["tps_base"].to_numpy(dtype=float)
            tps_t = grp["tps_tgt"].to_numpy(dtype=float)
            el_b = grp["elapsed_s_base"].to_numpy(dtype=float)
            el_t = grp["elapsed_s_tgt"].to_numpy(dtype=float)
            diff_pct = ((tps_t - tps_b) / np.maximum(1e-9, tps_b)) * 100.0
            spd = el_b / np.maximum(1e-9, el_t)
            st_pct = _ci95_and_p(diff_pct)
            st_spd = _ci95_and_p(spd)
            st_diff = _ci95_and_p(tps_t - tps_b)
            rows.append({
                "experiment_suite": suite,
                "baseline_group": baseline_group,
                "target_group": target,
                "workload_profile": prof,
                "num_transactions": int(n_tx),
                "capacity": int(cap),
                "n_pairs": int(len(grp)),
                "baseline_tps_mean": round(float(np.mean(tps_b)), 2),
                "target_tps_mean": round(float(np.mean(tps_t)), 2),
                "tps_diff_mean": st_diff["mean"],
                "tps_improvement_pct_mean": st_pct["mean"],
                "tps_improvement_pct_ci95_low": st_pct["ci95_low"],
                "tps_improvement_pct_ci95_high": st_pct["ci95_high"],
                "exploratory_p_value": st_pct["p_val"],
                "speedup_mean": st_spd["mean"],
                "all_states_equal": bool(grp["state_root_base"].eq(grp["state_root_tgt"]).all()),
            })
    return pd.DataFrame(rows)
