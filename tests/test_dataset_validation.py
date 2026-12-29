"""Tests for dataset validation, cleaning, quality diagnostics, and registry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_pipeline.data_cleaner import clean_dataset
from data_pipeline.data_validator import validate_action_outcome_dataset, validate_congestion_dataset
from data_pipeline.dataset_quality import compute_quality_report
from data_pipeline.dataset_registry import register_datasets
from data_pipeline.schema import IDENTIFIER_COLUMNS, PRIMARY_QML_FEATURES


def _valid_cong_df() -> pd.DataFrame:
    row = {c: 0 for c in IDENTIFIER_COLUMNS}
    row.update({
        "scenario_id": "train_scn_0001",
        "run_id": "run_1",
        "window_id": 0,
        "split": "train",
        "window_start_s": 0.0,
        "window_end_s": 1.0,
        "prediction_time_s": 1.0,
        "target_horizon_start_s": 1.0,
        "target_horizon_end_s": 2.0,
        "window_duration_s": 1.0,
        "current_config_id": "A2_BAL_P1_Z6",
        "transaction_arrival_rate": 1000.0,
        "mempool_size": 50,
        "network_latency_ms": 20.0,
        "conflict_ratio": 0.1,
        "cpu_utilisation": 40.0,
        "bandwidth_utilisation": 0.25,
        "future_congestion_level": "low",
    })
    return pd.DataFrame([row])


def test_validate_and_clean_congestion_and_action_datasets(tmp_path: Path) -> None:
    df = _valid_cong_df()
    assert validate_congestion_dataset(df)["valid"] is True
    assert validate_congestion_dataset(df.iloc[:0])["valid"] is False

    bad = df.copy()
    bad["future_congestion_level"] = "extreme"
    bad["cpu_utilisation"] = 120.0
    bad["target_horizon_start_s"] = 0.2
    res_bad = validate_congestion_dataset(bad)
    assert res_bad["valid"] is False
    assert len(res_bad["errors"]) >= 3

    missing_df = df.drop(columns=["mempool_size"])
    assert validate_congestion_dataset(missing_df)["valid"] is False

    nan_df = df.copy()
    nan_df.loc[0, "network_latency_ms"] = np.nan
    assert validate_congestion_dataset(nan_df)["valid"] is False

    dup_inf = pd.concat([df, df, df.assign(network_latency_ms=np.inf)], ignore_index=True)
    cleaned, stats = clean_dataset(dup_inf, ["scenario_id", "window_id"], list(PRIMARY_QML_FEATURES))
    assert len(cleaned) == 1
    assert stats["duplicates_removed"] == 2

    act_df = pd.DataFrame([{
        "scenario_id": "train_scn_0001", "window_id": 0, "action_id": "A0",
        "outcome_tps": 1000.0, "outcome_latency_ms": 15.0, "outcome_traffic_bytes": 5000.0,
        "outcome_delivery_ratio": 0.99, "objective_score": 0.7, "is_pareto_optimal": True,
    }])
    assert validate_action_outcome_dataset(act_df)["valid"] is True
    assert validate_action_outcome_dataset(act_df.iloc[:0])["valid"] is False
    assert validate_action_outcome_dataset(act_df.drop(columns=["action_id"]))["valid"] is False
    assert validate_action_outcome_dataset(act_df.assign(outcome_delivery_ratio=1.5))["valid"] is False

    q = compute_quality_report(df, act_df)
    assert q["congestion_rows"] == 1
    assert q["pareto_optimal_action_count"] == 1

    f = tmp_path / "cong.csv"
    df.to_csv(f, index=False)
    reg = register_datasets(tmp_path / "reg", {"cong": f}, extra_metadata={"note": "test"})
    payload = json.loads(reg.read_text(encoding="utf-8"))
    assert payload["ml_training_performed"] is False
    assert len(payload["datasets"]["cong"]["sha256"]) == 64
