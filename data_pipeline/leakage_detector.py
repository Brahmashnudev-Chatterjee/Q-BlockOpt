"""Automated data-leakage detector auditing feature sets, horizons, and splits."""

from __future__ import annotations

from typing import Any

import pandas as pd

from data_pipeline.dataset_splitter import verify_disjoint_scenarios
from data_pipeline.schema import FUTURE_TARGET_COLUMNS


def audit_no_leakage(
    df: pd.DataFrame,
    input_features: list[str],
    splits: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Audit three mandatory anti-leakage invariants.

    1. Zero future-target columns appear in ``input_features``.
    2. Every row satisfies ``prediction_time_s <= target_horizon_start_s``.
    3. Zero ``scenario_id`` overlaps across ``pilot``, ``train``, ``val``, ``test``, ``ood_test``.
    """
    issues: list[str] = []

    forbidden = set(FUTURE_TARGET_COLUMNS) | {c for c in input_features if c.startswith("future_") or c.startswith("outcome_")}
    leaked_cols = sorted(set(input_features) & forbidden)
    if leaked_cols:
        issues.append(f"Forbidden future columns in inputs: {leaked_cols}")

    temporal_violations = int((df["prediction_time_s"] > df["target_horizon_start_s"] + 1e-9).sum()) if {"prediction_time_s", "target_horizon_start_s"}.issubset(df.columns) else -1
    if temporal_violations != 0:
        issues.append(f"Temporal ordering violations: {temporal_violations}")

    split_check = verify_disjoint_scenarios(splits)
    if not split_check["disjoint"]:
        issues.append(f"Scenario overlap across splits: {split_check['overlaps']}")

    return {
        "leakage_free": len(issues) == 0,
        "leaked_columns": leaked_cols,
        "temporal_violations": temporal_violations,
        "splits_disjoint": split_check["disjoint"],
        "issues": issues,
    }
