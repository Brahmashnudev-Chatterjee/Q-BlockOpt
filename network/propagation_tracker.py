"""Tracks per-message propagation coverage, hop counts, and latency percentiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PayloadPropagationRecord:
    """Propagation timeline for one unique payload originating from one node."""

    payload_id: str
    origin_node: int
    created_sim_time_s: float
    total_nodes: int
    receptions: dict[int, tuple[float, int]] = field(default_factory=dict)  # node -> (sim_t, hops)

    def record_reception(self, node_id: int, sim_time_s: float, hops: int) -> bool:
        """Record first reception at ``node_id``; returns True if novel."""
        if node_id in self.receptions:
            return False
        self.receptions[node_id] = (sim_time_s, hops)
        return True

    @property
    def reached_count(self) -> int:
        return len(self.receptions)

    @property
    def coverage_ratio(self) -> float:
        return self.reached_count / max(1, self.total_nodes)

    def time_to_coverage_s(self, fraction: float) -> float | None:
        target = int(np.ceil(fraction * self.total_nodes))
        if self.reached_count < target:
            return None
        sorted_t = sorted(t - self.created_sim_time_s for t, _ in self.receptions.values())
        return max(0.0, float(sorted_t[target - 1]))

    def latencies_s(self) -> list[float]:
        return [
            max(0.0, t - self.created_sim_time_s)
            for nid, (t, _) in self.receptions.items()
            if nid != self.origin_node
        ]

    def hops_list(self) -> list[int]:
        return [h for nid, (_, h) in self.receptions.items() if nid != self.origin_node]


class PropagationTracker:
    """Aggregates propagation timelines across all unique payloads in a simulation run."""

    def __init__(self, total_nodes: int) -> None:
        self.total_nodes = total_nodes
        self.records: dict[str, PayloadPropagationRecord] = {}

    def register_origin(self, payload_id: str, origin_node: int, created_sim_time_s: float) -> None:
        if payload_id not in self.records:
            rec = PayloadPropagationRecord(
                payload_id=payload_id,
                origin_node=origin_node,
                created_sim_time_s=created_sim_time_s,
                total_nodes=self.total_nodes,
            )
            rec.record_reception(origin_node, created_sim_time_s, 0)
            self.records[payload_id] = rec

    def record_delivery(self, payload_id: str, node_id: int, sim_time_s: float, hops: int) -> bool:
        rec = self.records.get(payload_id)
        if rec is None:
            return False
        return rec.record_reception(node_id, sim_time_s, hops)

    def summarize(self) -> dict[str, Any]:
        if not self.records:
            return {
                "payload_count": 0,
                "delivery_ratio": 0.0,
                "mean_propagation_ms": None,
                "median_propagation_ms": None,
                "p95_propagation_ms": None,
                "p99_propagation_ms": None,
                "time_to_50_ms": None,
                "time_to_90_ms": None,
                "time_to_95_ms": None,
                "time_to_100_ms": None,
                "avg_hop_count": None,
                "max_hop_count": None,
                "incomplete_payloads": 0,
            }
        all_lats = [l * 1000.0 for r in self.records.values() for l in r.latencies_s()]
        all_hops = [h for r in self.records.values() for h in r.hops_list()]
        intended = sum(max(0, r.total_nodes - 1) for r in self.records.values())
        delivered = sum(max(0, r.reached_count - 1) for r in self.records.values())
        incomplete = sum(1 for r in self.records.values() if r.reached_count < r.total_nodes)

        def _mean_ttc(frac: float) -> float | None:
            vals = [r.time_to_coverage_s(frac) for r in self.records.values()]
            valid = [v * 1000.0 for v in vals if v is not None]
            return round(float(np.mean(valid)), 4) if valid else None

        return {
            "payload_count": len(self.records),
            "intended_pairs": intended,
            "delivered_pairs": delivered,
            "delivery_ratio": round(delivered / max(1, intended), 6),
            "mean_propagation_ms": round(float(np.mean(all_lats)), 4) if all_lats else None,
            "median_propagation_ms": round(float(np.median(all_lats)), 4) if all_lats else None,
            "p95_propagation_ms": round(float(np.percentile(all_lats, 95)), 4) if all_lats else None,
            "p99_propagation_ms": round(float(np.percentile(all_lats, 99)), 4) if all_lats else None,
            "time_to_50_ms": _mean_ttc(0.50),
            "time_to_90_ms": _mean_ttc(0.90),
            "time_to_95_ms": _mean_ttc(0.95),
            "time_to_100_ms": _mean_ttc(1.00),
            "avg_hop_count": round(float(np.mean(all_hops)), 4) if all_hops else None,
            "max_hop_count": int(max(all_hops)) if all_hops else None,
            "incomplete_payloads": incomplete,
        }
