"""Paired run-level statistical evaluation for Phase 4 network experiments."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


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


def compute_paired_network_comparison(six_df: pd.DataFrame) -> pd.DataFrame:
    """Compare G2, G3, G2_G3, G4, and G5 against paired G1 runs on identical hashes."""
    if six_df.empty:
        return pd.DataFrame()
    base = six_df[six_df["group"] == "G1"]
    if base.empty:
        return pd.DataFrame()

    keys = ["num_transactions", "seed", "dataset_hash"]
    rows: list[dict[str, Any]] = []
    for target in ("G2", "G3", "G2_G3", "G4", "G5"):
        tgt = six_df[six_df["group"] == target]
        if tgt.empty:
            continue
        merged = pd.merge(base, tgt, on=keys, suffixes=("_g1", "_tgt"), how="inner")
        if merged.empty:
            continue
        for n_tx, grp in merged.groupby("num_transactions", sort=True):
            b_bytes = grp["total_transmitted_bytes_g1"].to_numpy(dtype=float)
            t_bytes = grp["total_transmitted_bytes_tgt"].to_numpy(dtype=float)
            b_lat = grp["mean_propagation_ms_g1"].to_numpy(dtype=float)
            t_lat = grp["mean_propagation_ms_tgt"].to_numpy(dtype=float)
            b_tps = grp["local_measured_tps_g1"].to_numpy(dtype=float)
            t_tps = grp["local_measured_tps_tgt"].to_numpy(dtype=float)
            b_del = grp["delivery_ratio_g1"].to_numpy(dtype=float)
            t_del = grp["delivery_ratio_tgt"].to_numpy(dtype=float)

            traf_red = ((b_bytes - t_bytes) / np.maximum(1.0, b_bytes)) * 100.0
            lat_imp = ((b_lat - t_lat) / np.maximum(1e-6, b_lat)) * 100.0
            tps_imp = ((t_tps - b_tps) / np.maximum(1e-6, b_tps)) * 100.0

            st_traf = _ci95_and_p(traf_red)
            st_lat = _ci95_and_p(lat_imp)
            st_tps = _ci95_and_p(tps_imp)
            rows.append({
                "baseline_group": "G1",
                "target_group": target,
                "num_transactions": int(n_tx),
                "n_pairs": int(len(grp)),
                "g1_local_tps_mean": round(float(np.mean(b_tps)), 2),
                "target_local_tps_mean": round(float(np.mean(t_tps)), 2),
                "local_tps_improvement_pct_mean": st_tps["mean"],
                "local_tps_ci95_low": st_tps["ci95_low"],
                "local_tps_ci95_high": st_tps["ci95_high"],
                "g1_prop_latency_ms_mean": round(float(np.nanmean(b_lat)), 3),
                "target_prop_latency_ms_mean": round(float(np.nanmean(t_lat)), 3),
                "prop_latency_improvement_pct_mean": st_lat["mean"],
                "traffic_reduction_pct_mean": st_traf["mean"],
                "traffic_reduction_ci95_low": st_traf["ci95_low"],
                "traffic_reduction_ci95_high": st_traf["ci95_high"],
                "delivery_ratio_diff_mean": round(float(np.mean(t_del - b_del)), 5),
                "all_states_equal": bool(grp["state_root_g1"].eq(grp["state_root_tgt"]).all()),
                "exploratory_p_traffic": st_traf["p_val"],
            })
    return pd.DataFrame(rows)
