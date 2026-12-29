"""Tests for automated anti-leakage auditing."""

from __future__ import annotations

import pandas as pd

from data_pipeline.leakage_detector import audit_no_leakage
from data_pipeline.schema import ALL_INPUT_FEATURES


def test_audit_no_leakage_passes_clean_and_flags_all_three_violations() -> None:
    clean_df = pd.DataFrame([
        {"split": "train", "scenario_id": "s1", "prediction_time_s": 1.0, "target_horizon_start_s": 1.0},
        {"split": "test", "scenario_id": "s2", "prediction_time_s": 2.0, "target_horizon_start_s": 2.0},
    ])
    splits = {"train": clean_df.iloc[[0]], "test": clean_df.iloc[[1]]}
    ok = audit_no_leakage(clean_df, list(ALL_INPUT_FEATURES), splits)
    assert ok["leakage_free"] is True
    assert ok["leaked_columns"] == []
    assert ok["temporal_violations"] == 0
    assert ok["splits_disjoint"] is True

    # 1. Forbidden future column in inputs
    bad_col = audit_no_leakage(clean_df, list(ALL_INPUT_FEATURES) + ["future_wait_time_ms"], splits)
    assert bad_col["leakage_free"] is False
    assert "future_wait_time_ms" in bad_col["leaked_columns"]

    # 2. Temporal ordering violation
    bad_time_df = clean_df.copy()
    bad_time_df.loc[0, "target_horizon_start_s"] = 0.5
    bad_time = audit_no_leakage(bad_time_df, list(ALL_INPUT_FEATURES), splits)
    assert bad_time["leakage_free"] is False
    assert bad_time["temporal_violations"] == 1

    # 3. Split overlap
    bad_splits = {"train": clean_df.iloc[[0]], "test": clean_df.iloc[[0]]}
    bad_sp = audit_no_leakage(clean_df, list(ALL_INPUT_FEATURES), bad_splits)
    assert bad_sp["leakage_free"] is False
    assert bad_sp["splits_disjoint"] is False
