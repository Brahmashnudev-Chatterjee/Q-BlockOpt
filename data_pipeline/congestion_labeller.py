"""Future congestion labeller fit strictly on TRAIN split only (no leakage)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CongestionLabelThresholds:
    """Quantile thresholds derived strictly from the training split."""

    wait_scale: float
    growth_scale: float
    low_max: float
    high_min: float
    w_wait: float = 0.60
    w_growth: float = 0.40

    def to_dict(self) -> dict[str, Any]:
        return {
            "wait_scale": round(self.wait_scale, 6),
            "growth_scale": round(self.growth_scale, 6),
            "low_max": round(self.low_max, 6),
            "high_min": round(self.high_min, 6),
            "w_wait": self.w_wait,
            "w_growth": self.w_growth,
        }


def _composite_score(df: pd.DataFrame, wait_scale: float, growth_scale: float, w_wait: float, w_growth: float) -> np.ndarray:
    w_norm = np.clip(df["future_wait_time_ms"].to_numpy(dtype=float) / max(1e-6, wait_scale), 0.0, 2.0)
    g_raw = np.maximum(0.0, df["future_queue_growth"].to_numpy(dtype=float))
    g_norm = np.clip(g_raw / max(1e-6, growth_scale), 0.0, 2.0)
    return w_wait * w_norm + w_growth * g_norm


def fit_congestion_thresholds(
    train_df: pd.DataFrame,
    w_wait: float = 0.60,
    w_growth: float = 0.40,
) -> CongestionLabelThresholds:
    """Fit tertile (33rd / 67th percentile) congestion thresholds on TRAIN rows ONLY."""
    if train_df.empty:
        raise ValueError("Cannot fit congestion thresholds on an empty training DataFrame.")
    wait_scale = float(np.percentile(train_df["future_wait_time_ms"].to_numpy(dtype=float), 90))
    g_pos = np.maximum(0.0, train_df["future_queue_growth"].to_numpy(dtype=float))
    growth_scale = float(np.percentile(g_pos, 90))
    wait_scale = max(1.0, wait_scale)
    growth_scale = max(1.0, growth_scale)

    scores = _composite_score(train_df, wait_scale, growth_scale, w_wait, w_growth)
    low_max = float(np.quantile(scores, 1.0 / 3.0))
    high_min = float(np.quantile(scores, 2.0 / 3.0))
    if high_min <= low_max:
        high_min = low_max + 1e-4
    return CongestionLabelThresholds(
        wait_scale=wait_scale, growth_scale=growth_scale,
        low_max=low_max, high_min=high_min, w_wait=w_wait, w_growth=w_growth,
    )


def apply_congestion_labels(
    df: pd.DataFrame,
    thresholds: CongestionLabelThresholds,
) -> pd.DataFrame:
    """Apply frozen TRAIN-fitted congestion thresholds to any split."""
    out = df.copy()
    scores = _composite_score(out, thresholds.wait_scale, thresholds.growth_scale, thresholds.w_wait, thresholds.w_growth)
    out["future_congestion_score"] = np.round(scores, 6)
    labels = np.where(scores <= thresholds.low_max, "low", np.where(scores >= thresholds.high_min, "high", "moderate"))
    out["future_congestion_level"] = labels
    return out
