"""Deterministic offline network parameter evaluation helper (NO ML)."""

from __future__ import annotations

from typing import Any


def rank_network_configs(
    rows: list[dict[str, Any]],
    metric: str = "mean_propagation_ms",
    minimize: bool = True,
    min_delivery_ratio: float = 0.95,
) -> list[dict[str, Any]]:
    """Rank completed pilot configs meeting ``min_delivery_ratio`` threshold."""
    eligible = [
        r for r in rows
        if r.get(metric) is not None and float(r.get("delivery_ratio", 0.0)) >= min_delivery_ratio
    ]
    return sorted(eligible, key=lambda r: float(r[metric]), reverse=not minimize)
