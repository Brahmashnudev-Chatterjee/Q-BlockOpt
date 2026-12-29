"""Indexed O(N) NetworkX DAG builder for transaction dependency analysis.

Conflict ratio definition:
    ``conflict_ratio = count(nodes with in_degree > 0) / max(1, node_count)``
    i.e., the proportion of transactions inside a window that depend on at
    least one earlier canonical transaction.

Shared fee collector barrier rule:
    Transactions directly touching ``fee_collector`` act as explicit
    synchronisation barriers relative to preceding and following transactions
    whose deferred fee credits would otherwise commute. Ordinary transactions
    do NOT conflict on the fee collector account.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import networkx as nx

from blockchain.transaction import Transaction
from parallel.conflict_detector import detect_conflict
from parallel.read_write_sets import ReadWriteSet, extract_read_write_set


@dataclass
class DependencyGraphStats:
    """Quantitative metrics describing a constructed dependency DAG."""

    window_index: int
    node_count: int
    edge_count: int
    density: float
    conflicting_tx_count: int
    conflict_ratio: float
    num_stages: int
    max_stage_width: int
    mean_stage_width: float
    critical_path_length: int
    available_parallelism: float
    construction_time_ns: int
    is_acyclic: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_index": self.window_index,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "density": round(self.density, 6),
            "conflicting_tx_count": self.conflicting_tx_count,
            "conflict_ratio": round(self.conflict_ratio, 6),
            "num_stages": self.num_stages,
            "max_stage_width": self.max_stage_width,
            "mean_stage_width": round(self.mean_stage_width, 4),
            "critical_path_length": self.critical_path_length,
            "available_parallelism": round(self.available_parallelism, 4),
            "construction_time_ms": round(self.construction_time_ns / 1e6, 4),
            "is_acyclic": self.is_acyclic,
        }


def compute_graph_stats(dag: nx.DiGraph, window_index: int, construction_time_ns: int) -> DependencyGraphStats:
    """Compute exact DAG parallelism, stage width, and critical-path metrics."""
    n_nodes = dag.number_of_nodes()
    n_edges = dag.number_of_edges()
    is_dag = nx.is_directed_acyclic_graph(dag)
    if n_nodes == 0:
        return DependencyGraphStats(
            window_index=window_index, node_count=0, edge_count=0, density=0.0,
            conflicting_tx_count=0, conflict_ratio=0.0, num_stages=0,
            max_stage_width=0, mean_stage_width=0.0, critical_path_length=0,
            available_parallelism=0.0, construction_time_ns=construction_time_ns,
            is_acyclic=is_dag,
        )
    if not is_dag:
        raise RuntimeError("Dependency graph contains a cycle; canonical DAG invariant violated.")

    stages = list(nx.topological_generations(dag))
    stage_widths = [len(s) for s in stages]
    crit_len = len(stages)  # Longest chain length in nodes == number of topological generations
    conflicting = sum(1 for _, deg in dag.in_degree() if deg > 0)
    density = nx.density(dag) if n_nodes > 1 else 0.0

    return DependencyGraphStats(
        window_index=window_index,
        node_count=n_nodes,
        edge_count=n_edges,
        density=float(density),
        conflicting_tx_count=conflicting,
        conflict_ratio=conflicting / n_nodes,
        num_stages=len(stages),
        max_stage_width=max(stage_widths),
        mean_stage_width=sum(stage_widths) / len(stage_widths),
        critical_path_length=crit_len,
        available_parallelism=n_nodes / max(1, crit_len),
        construction_time_ns=construction_time_ns,
        is_acyclic=True,
    )


def build_dependency_graph(
    transactions: list[Transaction],
    fee_collector_address: str,
    window_index: int = 0,
    start_canonical_index: int = 0,
    cross_window_last_writers: dict[str, int] | None = None,
) -> tuple[nx.DiGraph, list[ReadWriteSet], DependencyGraphStats, dict[str, int]]:
    """Build a canonical acyclic dependency DAG in near-linear O(N * k) time.

    Uses indexed dictionaries tracking the most recent writer and readers per
    state key, avoiding quadratic all-pairs scans. Edges are always directed
    from strictly smaller canonical index to strictly larger canonical index,
    guaranteeing acyclicity by construction.
    """
    t0 = time.perf_counter_ns()
    dag = nx.DiGraph()
    rw_sets: list[ReadWriteSet] = []
    last_writer: dict[str, int] = {}
    readers_since_write: dict[str, list[int]] = {}
    last_fee_barrier: int | None = None
    last_seen_in_window: int | None = None
    # Note: cross_window_last_writers tracks external predecessor metadata for boundary reporting
    external_conflict_nodes: set[int] = set()

    for offset, tx in enumerate(transactions):
        node_id = start_canonical_index + offset
        rw = extract_read_write_set(tx, node_id, fee_collector_address)
        rw_sets.append(rw)
        dag.add_node(
            node_id,
            tx_id=tx.tx_id,
            sender=tx.sender,
            receiver=tx.receiver,
            canonical_index=node_id,
            touches_fee_collector=rw.touches_fee_collector_directly,
        )

        # Fee-collector barrier: synchronise with ALL preceding txs in window so
        # deferred fee credits from earlier txs are committed before reading/spending
        # the fee collector account directly.
        if rw.touches_fee_collector_directly:
            for prev_id in range(start_canonical_index, node_id):
                dag.add_edge(prev_id, node_id, kind="FEE_BARRIER")
            last_fee_barrier = node_id
        elif last_fee_barrier is not None:
            dag.add_edge(last_fee_barrier, node_id, kind="FEE_BARRIER")

        # RAW / WAW dependencies from last writer per accessed key
        for key in rw.reads:
            prev_w = last_writer.get(key)
            if prev_w is not None and prev_w != node_id:
                dag.add_edge(prev_w, node_id, kind="RAW", key=key)
            elif cross_window_last_writers and key in cross_window_last_writers:
                external_conflict_nodes.add(node_id)

        for key in rw.writes:
            prev_w = last_writer.get(key)
            if prev_w is not None and prev_w != node_id:
                dag.add_edge(prev_w, node_id, kind="WAW", key=key)
            for prev_r in readers_since_write.get(key, ()):
                if prev_r != node_id:
                    dag.add_edge(prev_r, node_id, kind="WAR", key=key)

        # Update tracking tables
        for key in rw.reads:
            readers_since_write.setdefault(key, []).append(node_id)
        for key in rw.writes:
            last_writer[key] = node_id
            readers_since_write[key] = []

        last_seen_in_window = node_id

    construction_ns = time.perf_counter_ns() - t0
    stats = compute_graph_stats(dag, window_index=window_index, construction_time_ns=construction_ns)

    # Record cross-window writers for boundary awareness
    out_writers = dict(cross_window_last_writers or {})
    out_writers.update(last_writer)
    dag.graph["external_conflict_nodes"] = sorted(external_conflict_nodes)
    return dag, rw_sets, stats, out_writers


def build_reference_dependency_graph(
    transactions: list[Transaction],
    fee_collector_address: str,
    start_canonical_index: int = 0,
) -> nx.DiGraph:
    """Simple O(N^2) reference DAG builder used strictly for unit-test verification."""
    dag = nx.DiGraph()
    rw_sets = [
        extract_read_write_set(tx, start_canonical_index + i, fee_collector_address)
        for i, tx in enumerate(transactions)
    ]
    for i, rw in enumerate(rw_sets):
        dag.add_node(rw.canonical_index, tx_id=rw.tx_id)
    for i in range(len(rw_sets)):
        for j in range(i + 1, len(rw_sets)):
            kind = detect_conflict(rw_sets[i], rw_sets[j])
            if kind is not None:
                dag.add_edge(rw_sets[i].canonical_index, rw_sets[j].canonical_index, kind=kind)
    return dag
