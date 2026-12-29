"""Tests for stateless parallel stage executor and immutable snapshot deltas."""

from __future__ import annotations

from experiments.workload_generator import generate_synthetic_workload
from parallel.config import ExecutionBackend
from parallel.dependency_graph import build_dependency_graph
from parallel.executor import execute_stage_deltas
from parallel.scheduler import schedule_dag
from parallel.worker_pool import ManagedWorkerPool


def test_executor_produces_valid_deltas_without_mutating_state() -> None:
    wl = generate_synthetic_workload(20, seed=42, num_accounts=30)
    snap_root_before = wl.initial_state.compute_state_root()
    tx_map = {i: t for i, t in enumerate(wl.transactions)}
    dag, _, _, _ = build_dependency_graph(wl.transactions, wl.initial_state.fee_collector_address)
    stage0 = schedule_dag(dag).stages[0]
    snap = {a.address: (a.balance, a.nonce) for a in wl.initial_state.list_accounts()}

    with ManagedWorkerPool(ExecutionBackend.THREAD, 2) as pool:
        deltas, elapsed_ns, fb = execute_stage_deltas(
            stage0, tx_map, snap, set(),
            wl.initial_state.fee_collector_address,
            ExecutionBackend.THREAD, pool.executor, chunk_size=8,
        )

    assert len(deltas) == len(stage0)
    assert elapsed_ns >= 0
    assert fb is False
    assert all(d.outcome == "VALID" for d in deltas)
    assert wl.initial_state.compute_state_root() == snap_root_before
