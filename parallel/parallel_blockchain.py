"""Conventional blockchain integrated with parallel transaction processing (Group G3).

Reuses ``blockchain.block.Block``, ``blockchain.mempool.Mempool``, and
``blockchain.state.AccountState`` while adding:
- Parallel Ed25519 signature verification (P1 / P3)
- Dependency-aware parallel state execution with deterministic fee reduction (P2 / P3)
- Exact canonical transaction ordering and identical final state roots to G1.
"""

from __future__ import annotations

import time
from typing import Any

from blockchain.block import Block, GENESIS_PREVIOUS_HASH, create_genesis_block
from blockchain.mempool import Mempool
from blockchain.state import AccountState
from blockchain.transaction import Transaction, TransactionStatus
from parallel.config import ExecutionBackend, ParallelConfig, TimingProfile
from parallel.dependency_graph import build_dependency_graph
from parallel.executor import execute_stage_deltas
from parallel.scheduler import schedule_dag
from parallel.signature_verifier import verify_signatures_batch
from parallel.state_coordinator import DeterministicStateCoordinator
from parallel.worker_pool import ManagedWorkerPool


class ParallelBlockchain:
    """Single-node multicore account-based blockchain simulator (Group G3)."""

    def __init__(
        self,
        initial_state: AccountState,
        block_capacity: int = 100,
        mempool_capacity: int = 200_000,
        parallel_config: ParallelConfig | None = None,
        record_per_tx_details: bool = True,
        worker_pool: ManagedWorkerPool | None = None,
    ) -> None:
        self.block_capacity = block_capacity
        self.config = parallel_config or ParallelConfig()
        self.record_per_tx_details = record_per_tx_details

        self.coordinator = DeterministicStateCoordinator(initial_state)
        self.genesis_state_snapshot = initial_state.snapshot()
        self.mempool = Mempool(max_capacity=mempool_capacity)
        genesis = create_genesis_block(self.coordinator.state.compute_state_root(), timestamp_ns=0)
        self.chain: list[Block] = [genesis]
        self._pending_block_txs: list[Transaction] = []

        self._external_pool = worker_pool
        self.submitted_count = 0
        self.valid_count = 0
        self.committed_count = 0
        self.rejected_records: list[dict[str, Any]] = []
        self.tx_records: list[dict[str, Any]] = []
        self.block_records: list[dict[str, Any]] = []
        self.graph_stats: list[dict[str, Any]] = []
        self.schedule_stats: list[dict[str, Any]] = []
        self.sig_stats: list[dict[str, Any]] = []

        # Timing accumulators (wall-clock ns; never summed across overlapping workers!)
        self.total_sig_verify_ns = 0
        self.total_graph_ns = 0
        self.total_schedule_ns = 0
        self.total_state_exec_ns = 0
        self.total_block_create_ns = 0
        self.total_block_commit_ns = 0
        self.total_mempool_wait_ns = 0
        self.worker_startup_ns = 0
        self.worker_shutdown_ns = 0
        self.fallback_events = 0
        self.sample_graph = None

    @property
    def state(self) -> AccountState:
        return self.coordinator.state

    @property
    def rejected_count(self) -> int:
        return len(self.rejected_records)

    def submit_transactions(self, transactions: list[Transaction]) -> int:
        accepted = 0
        for tx in transactions:
            self.submitted_count += 1
            ok, _ = self.mempool.add_transaction(tx)
            if ok:
                accepted += 1
            else:
                self.rejected_records.append(self.mempool.rejected_records[-1])
        return accepted

    def _commit_block(self) -> Block | None:
        if not self._pending_block_txs:
            return None
        t0 = time.perf_counter_ns()
        state_root = self.coordinator.finalize_state_root()
        blk = Block(
            index=len(self.chain),
            previous_hash=self.chain[-1].block_hash,
            timestamp_ns=t0,
            transactions=list(self._pending_block_txs),
            state_root=state_root,
        )
        blk.seal()
        self.total_block_create_ns += time.perf_counter_ns() - t0

        t1 = time.perf_counter_ns()
        self.chain.append(blk)
        for tx in blk.transactions:
            tx.status = TransactionStatus.COMMITTED
            tx.commit_ns = t1
            self.committed_count += 1
        t_end = time.perf_counter_ns()
        for tx in blk.transactions:
            tx.commit_ns = t_end
        self._pending_block_txs.clear()
        self.total_block_commit_ns += t_end - t1
        self.block_records.append(blk.to_summary_dict())
        return blk

    def _process_window(
        self,
        window_txs: list[Transaction],
        window_waits: list[int],
        window_idx: int,
        start_canon_idx: int,
        prev_writers: dict[str, int],
        pool: ManagedWorkerPool | None,
    ) -> dict[str, int]:
        executor = pool.executor if pool is not None else None
        fc_addr = self.coordinator.state.fee_collector_address

        # 1. Field validation + Ed25519 signature verification (seq / thread / process)
        sig_backend = self.config.backend if self.config.parallel_signatures else ExecutionBackend.SEQUENTIAL
        sig_results, s_stats = verify_signatures_batch(
            window_txs,
            backend=sig_backend,
            workers=self.config.workers if self.config.parallel_signatures else 1,
            chunk_size=self.config.chunk_size,
            executor=executor,
            timeout_s=self.config.worker_timeout_s,
            fallback_to_sequential=self.config.fallback_to_sequential,
        )
        self.total_sig_verify_ns += s_stats.wall_elapsed_ns
        self.sig_stats.append(s_stats.to_dict())
        if s_stats.fallback_triggered:
            self.fallback_events += 1

        # Filter to field-valid & signature-valid transactions in canonical order
        valid_txs: list[Transaction] = []
        valid_waits: dict[int, int] = {}
        for i, tx in enumerate(window_txs):
            self.total_mempool_wait_ns += window_waits[i]
            f_ok, f_reason = tx.validate_fields()
            if not f_ok:
                tx.status = TransactionStatus.REJECTED
                tx.validation_result = f_reason
                self.rejected_records.append({
                    "tx_id": tx.tx_id, "sender": tx.sender, "receiver": tx.receiver,
                    "nonce": tx.nonce, "stage": "VALIDATION", "reason": f_reason,
                    "wall_ns": time.perf_counter_ns(), "arrival_sim_time": tx.arrival_sim_time,
                })
                continue
            s_ok, s_reason = sig_results.get((i, tx.tx_id), (False, "MISSING_VERIFICATION_RESULT"))
            if not s_ok:
                tx.status = TransactionStatus.REJECTED
                tx.validation_result = s_reason
                self.rejected_records.append({
                    "tx_id": tx.tx_id, "sender": tx.sender, "receiver": tx.receiver,
                    "nonce": tx.nonce, "stage": "SIGNATURE", "reason": s_reason,
                    "wall_ns": time.perf_counter_ns(), "arrival_sim_time": tx.arrival_sim_time,
                })
                continue
            valid_txs.append(tx)
            valid_waits[start_canon_idx + len(valid_txs) - 1] = window_waits[i]

        if not valid_txs:
            return prev_writers

        tx_map = {start_canon_idx + j: tx for j, tx in enumerate(valid_txs)}
        wait_by_tx_id = {tx.tx_id: valid_waits[start_canon_idx + j] for j, tx in enumerate(valid_txs)}

        # 2. Sequential vs Dependency-Aware Parallel State Execution
        if not self.config.parallel_state:
            t_exec = time.perf_counter_ns()
            for j, tx in enumerate(valid_txs):
                tx.exec_start_ns = time.perf_counter_ns()
                self.coordinator.flush_deferred_fees()
                ok, reason = self.coordinator.state.apply_transaction(tx)
                tx.exec_end_ns = time.perf_counter_ns()
                if not ok:
                    tx.status = TransactionStatus.REJECTED
                    tx.validation_result = reason
                    self.rejected_records.append({
                        "tx_id": tx.tx_id, "sender": tx.sender, "receiver": tx.receiver,
                        "nonce": tx.nonce, "stage": "STATE_VALIDATION", "reason": reason,
                        "wall_ns": tx.exec_end_ns, "arrival_sim_time": tx.arrival_sim_time,
                    })
                    continue
                tx.status = TransactionStatus.VALIDATED
                tx.validation_result = "OK"
                self.valid_count += 1
                self._pending_block_txs.append(tx)
                if self.record_per_tx_details:
                    self.tx_records.append({
                        "tx_id": tx.tx_id, "arrival_wall_ns": tx.arrival_wall_ns,
                        "exec_end_ns": tx.exec_end_ns, "commit_ns": None,
                        "mempool_wait_ns": valid_waits[start_canon_idx + j],
                    })
                if len(self._pending_block_txs) >= self.block_capacity:
                    blk = self._commit_block()
                    if blk and self.record_per_tx_details:
                        self._backfill_commits(blk)
            self.total_state_exec_ns += time.perf_counter_ns() - t_exec
            return prev_writers

        # Dependency-aware parallel state execution (P2 / P3)
        dag, _, g_stats, out_writers = build_dependency_graph(
            valid_txs,
            fee_collector_address=fc_addr,
            window_index=window_idx,
            start_canonical_index=start_canon_idx,
            cross_window_last_writers=prev_writers,
        )
        self.total_graph_ns += g_stats.construction_time_ns
        self.graph_stats.append(g_stats.to_dict())
        if window_idx == 0 and self.sample_graph is None:
            self.sample_graph = dag

        sched = schedule_dag(dag, strategy=self.config.scheduler)
        self.total_schedule_ns += sched.scheduling_time_ns
        self.schedule_stats.append(sched.to_dict())

        for stage in sched.stages:
            snap = self.coordinator.read_snapshot_for_indices(stage, tx_map)
            deltas, exec_ns, fb = execute_stage_deltas(
                stage_indices=stage,
                tx_map=tx_map,
                snapshot_reader=snap,
                seen_tx_ids=self.coordinator.state._seen_tx_ids,
                fee_collector_address=fc_addr,
                backend=self.config.backend,
                executor=executor,
                chunk_size=self.config.chunk_size,
                timeout_s=self.config.worker_timeout_s,
            )
            self.total_state_exec_ns += exec_ns
            if fb:
                self.fallback_events += 1

            accepted_txs, new_rejs = self.coordinator.commit_deltas(deltas, tx_map, defer_fees=True)
            self.rejected_records.extend(new_rejs)
            for tx in accepted_txs:
                now_ns = time.perf_counter_ns()
                tx.exec_end_ns = now_ns
                self.valid_count += 1
                self._pending_block_txs.append(tx)
                if self.record_per_tx_details:
                    self.tx_records.append({
                        "tx_id": tx.tx_id, "arrival_wall_ns": tx.arrival_wall_ns,
                        "exec_end_ns": now_ns, "commit_ns": None,
                        "mempool_wait_ns": wait_by_tx_id.get(tx.tx_id, 0),
                    })
                if len(self._pending_block_txs) >= self.block_capacity:
                    blk = self._commit_block()
                    if blk and self.record_per_tx_details:
                        self._backfill_commits(blk)
        return out_writers

    def _backfill_commits(self, blk: Block) -> None:
        if not self.tx_records:
            return
        start = max(0, len(self.tx_records) - blk.tx_count)
        for i, tx in zip(range(start, len(self.tx_records)), blk.transactions):
            if self.tx_records[i]["commit_ns"] is None:
                self.tx_records[i]["commit_ns"] = tx.commit_ns

    def process_mempool(self, flush_final: bool = True) -> dict[str, Any]:
        """Drain FIFO mempool in bounded scheduling windows and commit blocks."""
        own_pool = self._external_pool is None and (self.config.parallel_signatures or self.config.parallel_state)
        pool = self._external_pool
        if own_pool:
            pool = ManagedWorkerPool(self.config.backend, self.config.workers)
            pool.start()
            self.worker_startup_ns += pool.startup_time_ns

        try:
            window_idx = 0
            canon_cursor = 0
            prev_writers: dict[str, int] = {}
            while self.mempool.size > 0:
                w_txs: list[Transaction] = []
                w_waits: list[int] = []
                for _ in range(self.config.window_size):
                    popped = self.mempool.pop_next()
                    if popped is None:
                        break
                    tx, wait_ns = popped
                    w_txs.append(tx)
                    w_waits.append(wait_ns)
                if not w_txs:
                    break
                prev_writers = self._process_window(w_txs, w_waits, window_idx, canon_cursor, prev_writers, pool)
                canon_cursor += len(w_txs)
                window_idx += 1

            self.coordinator.flush_deferred_fees()
            if flush_final and self._pending_block_txs:
                blk = self._commit_block()
                if blk and self.record_per_tx_details:
                    self._backfill_commits(blk)
        finally:
            if own_pool and pool is not None:
                pool.shutdown()
                self.worker_shutdown_ns += pool.shutdown_time_ns

        return {
            "committed_total": self.committed_count,
            "rejected_total": self.rejected_count,
            "block_count": len(self.chain) - 1,
            "fallback_events": self.fallback_events,
            "reexecution_count": self.coordinator.reexecution_count,
        }

    def verify_chain_integrity(self) -> tuple[bool, str]:
        self.coordinator.flush_deferred_fees()
        prev = GENESIS_PREVIOUS_HASH
        for blk in self.chain:
            ok, reason = blk.verify_integrity(expected_previous_hash=prev)
            if not ok:
                return False, f"BLOCK_{blk.index}_{reason}"
            prev = blk.block_hash
        if not self.coordinator.state.verify_supply_conservation():
            return False, "SUPPLY_CONSERVATION_VIOLATED"
        return True, "OK"
