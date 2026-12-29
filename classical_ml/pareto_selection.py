"""Multi-objective Pareto frontier & development-only classical model recommendation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from data_pipeline.pareto_analysis import compute_pareto_mask


def compute_classical_model_pareto(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pareto frontier across quality, calibration, robustness, latency, memory & size.

    Maximize: ``macro_f1``, ``high_recall``, ``noise10_macro_f1``
    Minimize: ``log_loss`` (using worst value when null), ``single_latency_median_ms``,
              ``train_wall_s``, ``peak_rss_mb``, ``file_size_kb``.
    """
    out = df.copy()
    max_cols = [c for c in ("macro_f1", "high_recall", "noise10_macro_f1") if c in out.columns]
    min_cols = [c for c in ("log_loss", "single_latency_median_ms", "train_wall_s", "peak_rss_mb", "file_size_kb") if c in out.columns]

    # Substitute conservative worst-case penalty ONLY inside temporary Pareto ranking matrix
    tmp = out.copy()
    for c in min_cols:
        if tmp[c].isna().any():
            tmp[c] = tmp[c].fillna(float(tmp[c].max()) * 1.1 if tmp[c].notna().any() else 10.0)
    for c in max_cols:
        if tmp[c].isna().any():
            tmp[c] = tmp[c].fillna(0.0)

    out["is_pareto_optimal"] = compute_pareto_mask(tmp, maximize_cols=max_cols, minimize_cols=min_cols)
    return out


def build_recommendations(pareto_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Produce development-only reference model recommendations (no models discarded!)."""
    df = pareto_df.copy()
    best_general = df.sort_values(["macro_f1", "high_recall"], ascending=False).iloc[0]
    low_oh_pool = df[df["single_latency_median_ms"] <= 1.2]
    if low_oh_pool.empty:
        low_oh_pool = df
    best_low_oh = low_oh_pool.sort_values(["macro_f1", "single_latency_median_ms"], ascending=[False, True]).iloc[0]
    qsvm_row = df[df["model"] == "svm_rbf"].iloc[0] if "svm_rbf" in df["model"].values else best_general
    vqc_row = df[df["model"] == "mlp_32_16"].iloc[0] if "mlp_32_16" in df["model"].values else best_general

    def _entry(row: pd.Series, rationale: str) -> dict[str, Any]:
        return {
            "model": str(row["model"]),
            "val_macro_f1": float(row["macro_f1"]),
            "val_high_recall": float(row["high_recall"]),
            "single_latency_median_ms": float(row["single_latency_median_ms"]),
            "rationale": rationale,
        }

    return {
        "general_congestion_prediction": _entry(best_general, "Highest development validation Macro F1 and strong high-congestion recall."),
        "kernel_counterpart_for_qsvm": _entry(qsvm_row, "Direct RBF-kernel classical counterpart to QSVM (with group-safe calibrated variant)."),
        "neural_counterpart_for_vqc": _entry(vqc_row, "Compact (32,16) neural classical counterpart to the 6-qubit VQC."),
        "low_overhead_controller_inference": _entry(best_low_oh, "Best validation Macro F1 within <=1.2 ms single-observation pipeline latency budget."),
    }
