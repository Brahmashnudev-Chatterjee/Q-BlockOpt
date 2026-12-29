"""Tests for scenario-disjoint dataset splitting."""

from __future__ import annotations

import pandas as pd

from data_pipeline.dataset_splitter import split_by_column, verify_disjoint_scenarios


def test_split_by_column_detects_clean_and_overlapping_scenarios() -> None:
    df = pd.DataFrame([
        {"split": "train", "scenario_id": "s1"},
        {"split": "train", "scenario_id": "s2"},
        {"split": "val", "scenario_id": "s3"},
        {"split": "test", "scenario_id": "s4"},
    ])
    splits = split_by_column(df)
    chk = verify_disjoint_scenarios(splits)
    assert chk["disjoint"] is True
    assert chk["split_scenarios"] == {"test": 1, "train": 2, "val": 1}

    bad_splits = {
        "train": pd.DataFrame({"scenario_id": ["s1", "s2"]}),
        "test": pd.DataFrame({"scenario_id": ["s2", "s3"]}),
    }
    bad_chk = verify_disjoint_scenarios(bad_splits)
    assert bad_chk["disjoint"] is False
    assert bad_chk["overlaps"] == {"test__train": ["s2"]}
