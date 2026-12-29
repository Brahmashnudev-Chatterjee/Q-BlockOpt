"""Derived causal feature engineering utilities (no future inputs allowed)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_causal_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable causal ratio/pressure features derived strictly from current inputs."""
    out = df.copy()
    out["queue_pressure_index"] = np.round(
        (out["mempool_size"].to_numpy(dtype=float) / np.maximum(1.0, out["transaction_arrival_rate"].to_numpy(dtype=float))),
        5,
    )
    out["congestion_load_product"] = np.round(
        out["cpu_utilisation"].to_numpy(dtype=float) / 100.0 * out["bandwidth_utilisation"].to_numpy(dtype=float),
        5,
    )
    out["latency_per_hop_proxy"] = np.round(
        out["network_latency_ms"].to_numpy(dtype=float) / np.maximum(1.0, np.log2(np.maximum(2.0, out["node_count"].to_numpy(dtype=float)))),
        4,
    )
    return out
