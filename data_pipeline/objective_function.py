"""Multi-objective utility function for scoring candidate blockchain configurations."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_objective_scores(
    df: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Compute transparent normalized multi-objective utility score per scenario/state group.

    Higher is better: rewards high throughput & delivery coverage, penalises
    high latency & excessive transmitted network bytes.
    """
    if df.empty:
        return np.array([], dtype=float)
    w = weights or {"throughput": 0.35, "latency": 0.30, "traffic": 0.20, "delivery": 0.15}

    def _norm(vals: np.ndarray, invert: bool = False) -> np.ndarray:
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if hi - lo < 1e-12:
            return np.full_like(vals, 0.5, dtype=float)
        scaled = (vals - lo) / (hi - lo)
        return (1.0 - scaled) if invert else scaled

    tps_n = _norm(df["outcome_tps"].to_numpy(dtype=float), invert=False)
    lat_n = _norm(df["outcome_latency_ms"].to_numpy(dtype=float), invert=True)
    trf_n = _norm(df["outcome_traffic_bytes"].to_numpy(dtype=float), invert=True)
    del_n = _norm(df["outcome_delivery_ratio"].to_numpy(dtype=float), invert=False)
    return (
        w["throughput"] * tps_n
        + w["latency"] * lat_n
        + w["traffic"] * trf_n
        + w["delivery"] * del_n
    )
