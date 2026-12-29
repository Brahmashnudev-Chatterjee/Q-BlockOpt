"""Tests for deterministic DAG scheduling strategies."""

from __future__ import annotations

import pytest

from experiments.workload_generator import generate_synthetic_workload
from parallel.config import SchedulerStrategy
from parallel.dependency_graph import build_dependency_graph
from parallel.scheduler import schedule_dag


@pytest.mark.parametrize(
    "strategy",
    (SchedulerStrategy.STAGE_BASED, SchedulerStrategy.FIFO_READY, SchedulerStrategy.CRITICAL_PATH_PRIORITY),
)
def test_scheduler_respects_all_dag_edges(strategy: SchedulerStrategy) -> None:
    wl = generate_synthetic_workload(50, seed=42, profile="high_conflict", num_accounts=20)
    dag, _, _, _ = build_dependency_graph(wl.transactions, wl.initial_state.fee_collector_address)
    sched = schedule_dag(dag, strategy=strategy)
    assert len(sched.ordered_nodes) == 50
    pos = {node: idx for idx, node in enumerate(sched.ordered_nodes)}
    for u, v in dag.edges():
        assert pos[u] < pos[v]
    assert sched.to_dict()["total_nodes"] == 50
