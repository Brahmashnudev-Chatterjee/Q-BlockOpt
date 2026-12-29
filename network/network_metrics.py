"""Quantitative network communication metric definitions."""

from __future__ import annotations


def delivery_ratio(delivered_pairs: int, intended_pairs: int) -> float:
    if intended_pairs <= 0:
        return 0.0
    return delivered_pairs / float(intended_pairs)


def communication_overhead_ratio(total_transmitted_bytes: int, unique_useful_bytes: int) -> float | None:
    if unique_useful_bytes <= 0:
        return None
    return total_transmitted_bytes / float(unique_useful_bytes)


def network_traffic_reduction_pct(reference_bytes: float, optimised_bytes: float) -> float | None:
    if reference_bytes <= 0:
        return None
    return ((reference_bytes - optimised_bytes) / reference_bytes) * 100.0


def propagation_latency_improvement_pct(reference_ms: float | None, optimised_ms: float | None) -> float | None:
    if reference_ms is None or optimised_ms is None or reference_ms <= 0:
        return None
    return ((reference_ms - optimised_ms) / reference_ms) * 100.0
