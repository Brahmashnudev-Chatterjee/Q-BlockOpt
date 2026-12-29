"""Deterministic DAG transaction schedulers (FIFO-ready, stage-based, critical-path)."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import time
from typing import Any

import networkx as nx

from parallel.config import SchedulerStrategy


@dataclass(frozen=True)
class ScheduleResult:
    """Deterministic execution schedule produced from a dependency DAG."""

    strategy: str
    stages: list[list[int]]
    ordered_nodes: list[int]
    critical_path_depth: dict[int, int]
    scheduling_time_ns: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "num_stages": len(self.stages),
            "total_nodes": len(self.ordered_nodes),
            "max_stage_width": max((len(s) for s in self.stages), default=0),
            "scheduling_time_ms": round(self.scheduling_time_ns / 1e6, 4),
        }


def _compute_heights(dag: nx.DiGraph) -> dict[int, int]:
    """Compute longest remaining path length (critical-path priority) for every node."""
    heights: dict[int, int] = {}
    for node in reversed(list(nx.topological_sort(dag))):
        succs = list(dag.successors(node))
        heights[node] = 1 + max((heights[s] for s in succs), default=0)
    return heights


def schedule_dag(
    dag: nx.DiGraph,
    strategy: SchedulerStrategy = SchedulerStrategy.STAGE_BASED,
) -> ScheduleResult:
    """Produce a deterministic stage schedule preserving every dependency edge."""
    t0 = time.perf_counter_ns()
    if dag.number_of_nodes() == 0:
        return ScheduleResult(
            strategy=strategy.value,
            stages=[],
            ordered_nodes=[],
            critical_path_depth={},
            scheduling_time_ns=time.perf_counter_ns() - t0,
        )

    heights = _compute_heights(dag)

    if strategy == SchedulerStrategy.STAGE_BASED:
        stages = [sorted(gen) for gen in nx.topological_generations(dag)]
        ordered = [n for stage in stages for n in stage]
    elif strategy == SchedulerStrategy.FIFO_READY:
        in_deg = {n: dag.in_degree(n) for n in dag.nodes()}
        heap = sorted([n for n, d in in_deg.items() if d == 0])
        heapq.heapify(heap)
        stages = []
        ordered = []
        while heap:
            # Flush currently ready wave in canonical FIFO order
            wave = []
            while heap:
                wave.append(heapq.heappop(heap))
            stages.append(wave)
            ordered.extend(wave)
            for u in wave:
                for v in dag.successors(u):
                    in_deg[v] -= 1
                    if in_deg[v] == 0:
                        heapq.heappush(heap, v)
    elif strategy == SchedulerStrategy.CRITICAL_PATH_PRIORITY:
        in_deg = {n: dag.in_degree(n) for n in dag.nodes()}
        # Max-heap by remaining critical-path height, tie-break by canonical index
        heap_cp = [(-heights[n], n) for n, d in in_deg.items() if d == 0]
        heapq.heapify(heap_cp)
        stages = []
        ordered = []
        while heap_cp:
            wave_items = []
            while heap_cp:
                wave_items.append(heapq.heappop(heap_cp))
            wave = [n for _, n in wave_items]
            stages.append(wave)
            ordered.extend(wave)
            for u in wave:
                for v in dag.successors(u):
                    in_deg[v] -= 1
                    if in_deg[v] == 0:
                        heapq.heappush(heap_cp, (-heights[v], v))
    else:
        raise ValueError(f"Unsupported scheduler strategy: {strategy!r}")

    return ScheduleResult(
        strategy=strategy.value,
        stages=stages,
        ordered_nodes=ordered,
        critical_path_depth=heights,
        scheduling_time_ns=time.perf_counter_ns() - t0,
    )
