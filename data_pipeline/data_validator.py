"""Schema, range, nullability, and integrity validator for Phase 5 datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from data_pipeline.schema import CONGESTION_CLASSES, IDENTIFIER_COLUMNS, PRIMARY_QML_FEATURES


def validate_congestion_dataset(df: pd.DataFrame) -> dict[str, Any]:
    errors: list[str] = []
    if df.empty:
        return {"valid": False, "errors": ["Dataset is empty"], "row_count": 0}

    required = list(IDENTIFIER_COLUMNS) + list(PRIMARY_QML_FEATURES) + ["future_congestion_level"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    if not errors:
        null_counts = int(df[required].isna().sum().sum())
        if null_counts > 0:
            errors.append(f"Unexpected null values in required columns: {null_counts}")

        bad_classes = set(df["future_congestion_level"].unique()) - set(CONGESTION_CLASSES)
        if bad_classes:
            errors.append(f"Invalid congestion classes: {sorted(bad_classes)}")

        num_cols = list(PRIMARY_QML_FEATURES)
        if not bool(np.isfinite(df[num_cols].to_numpy(dtype=float)).all()):
            errors.append("Non-finite values detected in primary QML features")

        if bool((df["target_horizon_start_s"] < df["prediction_time_s"] - 1e-9).any()):
            errors.append("Target horizon starts before prediction timestamp")

        if bool((df["cpu_utilisation"] < 0).any() or (df["cpu_utilisation"] > 100.01).any()):
            errors.append("cpu_utilisation outside [0, 100]")

    return {
        "valid": len(errors) == 0,
        "row_count": int(len(df)),
        "scenario_count": int(df["scenario_id"].nunique()) if "scenario_id" in df.columns else 0,
        "errors": errors,
    }


def validate_action_outcome_dataset(df: pd.DataFrame) -> dict[str, Any]:
    errors: list[str] = []
    if df.empty:
        return {"valid": False, "errors": ["Dataset is empty"], "row_count": 0}
    required = ["scenario_id", "window_id", "action_id", "outcome_tps", "outcome_latency_ms", "outcome_traffic_bytes", "outcome_delivery_ratio", "objective_score"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")
    else:
        if int(df[required].isna().sum().sum()) > 0:
            errors.append("Unexpected nulls in action-outcome columns")
        if bool((df["outcome_delivery_ratio"] < 0).any() or (df["outcome_delivery_ratio"] > 1.001).any()):
            errors.append("outcome_delivery_ratio outside [0, 1]")
    return {
        "valid": len(errors) == 0,
        "row_count": int(len(df)),
        "errors": errors,
    }
