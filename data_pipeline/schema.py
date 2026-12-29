"""Canonical column schema definitions for Phase 5 ML/QML datasets."""

from __future__ import annotations

PRIMARY_QML_FEATURES: tuple[str, ...] = (
    "transaction_arrival_rate",
    "mempool_size",
    "network_latency_ms",
    "conflict_ratio",
    "cpu_utilisation",
    "bandwidth_utilisation",
)

AUXILIARY_FEATURES: tuple[str, ...] = (
    "batch_occupancy_ratio",
    "compression_ratio",
    "worker_utilisation",
    "network_queue_depth",
    "message_loss_ratio",
    "delivery_coverage",
    "arrival_rate_delta",
    "mempool_growth_rate",
    "avg_degree",
    "node_count",
    "bandwidth_mbps",
    "base_delay_ms",
)

ALL_INPUT_FEATURES: tuple[str, ...] = PRIMARY_QML_FEATURES + AUXILIARY_FEATURES

IDENTIFIER_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "run_id",
    "window_id",
    "split",
    "window_start_s",
    "window_end_s",
    "prediction_time_s",
    "target_horizon_start_s",
    "target_horizon_end_s",
    "window_duration_s",
    "current_config_id",
)

CONGESTION_CLASSES: tuple[str, ...] = ("low", "moderate", "high")

FUTURE_TARGET_COLUMNS: tuple[str, ...] = (
    "future_queue_growth",
    "future_wait_time_ms",
    "future_congestion_score",
    "future_congestion_level",
)

ACTION_OUTCOME_COLUMNS: tuple[str, ...] = (
    "action_id",
    "batch_capacity",
    "workers",
    "strategy",
    "compression_level",
    "gossip_fanout",
    "message_batch_size",
    "outcome_tps",
    "outcome_latency_ms",
    "outcome_traffic_bytes",
    "outcome_delivery_ratio",
    "outcome_compression_ratio",
    "objective_score",
    "is_pareto_optimal",
)
