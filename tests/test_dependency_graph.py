"""Tests for RW-sets, conflict detection, indexed DAG builder, and fee barriers."""

from __future__ import annotations

import networkx as nx

from blockchain.account import derive_fee_collector_keypair, derive_test_keypair
from blockchain.transaction import create_signed_transaction
from experiments.workload_generator import generate_synthetic_workload
from parallel.dependency_graph import build_dependency_graph, build_reference_dependency_graph
from parallel.read_write_sets import extract_read_write_set


def test_indexed_dag_matches_reference_reachability_on_random_workload() -> None:
    wl = generate_synthetic_workload(40, seed=42, profile="hotspot", num_accounts=12)
    fc = wl.initial_state.fee_collector_address
    dag, rw_sets, stats, _ = build_dependency_graph(wl.transactions, fc)
    ref = build_reference_dependency_graph(wl.transactions, fc)

    assert nx.is_directed_acyclic_graph(dag)
    assert stats.is_acyclic is True
    assert stats.node_count == 40
    assert len(rw_sets) == 40

    # Transitive closure (causal ordering constraints) must match reference identically!
    tc_dag = nx.transitive_closure_dag(dag)
    tc_ref = nx.transitive_closure_dag(ref)
    assert set(tc_dag.edges()) == set(tc_ref.edges())


def test_self_transfer_and_fee_collector_barrier_rw_sets() -> None:
    fc = derive_fee_collector_keypair(seed=0)
    u0 = derive_test_keypair(seed=42, index=0)
    tx_self = create_signed_transaction(u0, u0.address, amount=10, fee=1, nonce=0)
    rw_self = extract_read_write_set(tx_self, 0, fc.address)
    assert rw_self.is_self_transfer is True
    assert rw_self.touches_fee_collector_directly is False

    tx_fc = create_signed_transaction(u0, fc.address, amount=10, fee=1, nonce=1)
    rw_fc = extract_read_write_set(tx_fc, 1, fc.address)
    assert rw_fc.touches_fee_collector_directly is True

    dag, _, stats, _ = build_dependency_graph([tx_self, tx_fc], fc.address)
    assert dag.has_edge(0, 1)
    assert stats.num_stages == 2
