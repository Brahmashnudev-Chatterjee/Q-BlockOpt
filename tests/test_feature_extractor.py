"""Tests for causal feature extraction and derived interaction features."""

from __future__ import annotations

import pandas as pd

from data_pipeline.feature_engineering import add_causal_interaction_features
from data_pipeline.feature_extractor import extract_observation_features
from data_pipeline.schema import ALL_INPUT_FEATURES


def test_extract_observation_features_and_deltas() -> None:
    paired = {
        "window_id": 1,
        "window_start_s": 1.0,
        "window_end_s": 2.0,
        "prediction_time_s": 2.0,
        "target_horizon_start_s": 2.0,
        "target_horizon_end_s": 3.0,
        "window_duration_s": 1.0,
        "future_queue_growth": 50.0,
        "future_wait_time_ms": 12.5,
        "current_step": {
            "transaction_arrival_rate": 1500.0,
            "mempool_size": 120,
            "network_latency_ms": 25.0,
            "conflict_ratio": 0.25,
            "cpu_utilisation": 60.0,
            "bandwidth_utilisation": 0.4,
            "batch_occupancy_ratio": 0.75,
            "compression_ratio": 2.3,
            "worker_utilisation": 0.58,
            "network_queue_depth": 5,
            "message_loss_ratio": 0.01,
            "delivery_coverage": 0.99,
            "avg_degree": 4.0,
            "node_count": 20,
            "bandwidth_mbps": 20.0,
            "base_delay_ms": 20.0,
        },
    }
    row = extract_observation_features(
        "train_scn_0001", "run_1", "train", "A2_BAL_P1_Z6", paired, prev_arrival_rate=1000.0, prev_mempool_size=80.0
    )
    for col in ALL_INPUT_FEATURES:
        assert col in row
    assert row["arrival_rate_delta"] == 500.0
    assert row["mempool_growth_rate"] == 40.0
    assert row["future_queue_growth"] == 50.0

    df_eng = add_causal_interaction_features(pd.DataFrame([row]))
    assert {"queue_pressure_index", "congestion_load_product", "latency_per_hop_proxy"}.issubset(df_eng.columns)
    assert df_eng["queue_pressure_index"].iloc[0] > 0
