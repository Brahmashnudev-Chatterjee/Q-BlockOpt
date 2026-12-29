"""Causal feature extractor mapping current observation windows to schema columns."""

from __future__ import annotations

from typing import Any


def extract_observation_features(
    scenario_id: str,
    run_id: str,
    split: str,
    current_config_id: str,
    paired_window: dict[str, Any],
    prev_arrival_rate: float | None = None,
    prev_mempool_size: float | None = None,
) -> dict[str, Any]:
    """Extract ONLY features observable by ``prediction_time_s`` (zero future leakage)."""
    cur = paired_window["current_step"]
    arr_rate = float(cur["transaction_arrival_rate"])
    mempool_sz = int(cur["mempool_size"])
    w_dur = max(1e-6, float(paired_window["window_duration_s"]))

    arr_delta = (arr_rate - prev_arrival_rate) if prev_arrival_rate is not None else 0.0
    mp_growth = ((mempool_sz - prev_mempool_size) / w_dur) if prev_mempool_size is not None else 0.0

    return {
        # Identifiers
        "scenario_id": scenario_id,
        "run_id": run_id,
        "window_id": int(paired_window["window_id"]),
        "split": split,
        "window_start_s": paired_window["window_start_s"],
        "window_end_s": paired_window["window_end_s"],
        "prediction_time_s": paired_window["prediction_time_s"],
        "target_horizon_start_s": paired_window["target_horizon_start_s"],
        "target_horizon_end_s": paired_window["target_horizon_end_s"],
        "window_duration_s": paired_window["window_duration_s"],
        "current_config_id": current_config_id,
        # 6 Primary QML Input Features
        "transaction_arrival_rate": round(arr_rate, 4),
        "mempool_size": mempool_sz,
        "network_latency_ms": round(float(cur["network_latency_ms"]), 4),
        "conflict_ratio": round(float(cur["conflict_ratio"]), 5),
        "cpu_utilisation": round(float(cur["cpu_utilisation"]), 4),
        "bandwidth_utilisation": round(float(cur["bandwidth_utilisation"]), 6),
        # Auxiliary Features
        "batch_occupancy_ratio": round(float(cur["batch_occupancy_ratio"]), 4),
        "compression_ratio": round(float(cur["compression_ratio"]), 4),
        "worker_utilisation": round(float(cur["worker_utilisation"]), 4),
        "network_queue_depth": int(cur["network_queue_depth"]),
        "message_loss_ratio": round(float(cur["message_loss_ratio"]), 5),
        "delivery_coverage": round(float(cur["delivery_coverage"]), 5),
        "arrival_rate_delta": round(arr_delta, 4),
        "mempool_growth_rate": round(mp_growth, 4),
        "avg_degree": round(float(cur["avg_degree"]), 3),
        "node_count": int(cur["node_count"]),
        "bandwidth_mbps": float(cur["bandwidth_mbps"]),
        "base_delay_ms": float(cur["base_delay_ms"]),
        # Strictly Future Targets (never fed as inputs!)
        "future_queue_growth": paired_window["future_queue_growth"],
        "future_wait_time_ms": paired_window["future_wait_time_ms"],
    }
