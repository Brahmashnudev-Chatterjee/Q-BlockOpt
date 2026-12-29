"""Layer 2 rollup-inspired simulator integrated with parallel engine (Group G2_G3).

Preserves the exact Layer 2 trust model, canonical serialization, lossless zlib
compression, local DA store, commitment-only settlement, and full replay audit.
"""

from __future__ import annotations

import time
from typing import Any

from blockchain.block import compute_merkle_root
from blockchain.state import AccountState
from blockchain.transaction import Transaction, TransactionStatus
from layer2.batch import GENESIS_BATCH_COMMITMENT, RollupBatch
from layer2.compression import compress_payload, serialize_transactions_canonical
from layer2.data_availability import LocalDataAvailabilityStore
from layer2.metrics import Layer2RunMetrics
from layer2.settlement import Layer1SettlementLedger
from layer2.transaction_pool import Layer2TransactionPool
from parallel.config import ExecutionBackend, ParallelConfig
from parallel.dependency_graph import build_dependency_graph
from parallel.executor import execute_stage_deltas
from parallel.scheduler import schedule_dag
from parallel.signature_verifier import verify_signatures_batch
from parallel.state_coordinator import DeterministicStateCoordinator
from parallel.worker_pool import ManagedWorkerPool


class ParallelRollup:
    """Intermediate ablation group G2_G3: Layer 2 batching + parallel execution."""

    def __init__(
        self,
        initial_state: AccountState,
        batch_capacity: int = 100,
        compression_level: int | None = 6,
        parallel_config: ParallelConfig | None = None,
        pool_capacity: int = 200_000,
        record_per_tx_details: bool = True,
        worker_pool: ManagedWorkerPool | None = None,
    ) -> None:
        self.batch_capacity = batch_capacity
        self.compression_level = compression_level
        self.config = parallel_config or ParallelConfig()
        self.record_per_tx_details = record_per_tx_details
        self._external_pool = worker_pool

        self.genesis_state_snapshot = initial_state.snapshot()
        self.coordinator = DeterministicStateCoordinator(initial_state)
        self.pool = Layer2TransactionPool(max_capacity=pool_capacity)
        self.da_store = LocalDataAvailabilityStore(persist_to_disk=False)
        self.settlement = Layer1SettlementLedger(self.genesis_state_snapshot)
        self.metrics = Layer2RunMetrics()

        self._pending_batch_txs: list[Transaction] = []
        self._batch_pre_root = self.coordinator.state.compute_state_root()
        self._prev_commit = GENESIS_BATCH_COMMITMENT
        self._next_seq = 0
        self.batches: list[RollupBatch] = []
        self.tx_records: list[dict[str, Any]] = []
        self.rejected_records: list[dict[str, Any]] = []
        self.graph_stats: list[dict[str, Any]] = []
        self.total_graph_ns = 0
        self.total_schedule_ns = 0
        self.worker_startup_ns = 0
        self.worker_shutdown_ns = 0
        self.fallback_events = 0

    @property
    def state(self) -> AccountState:
        return self.coordinator.state

    def submit_transactions(self, transactions: list[Transaction]) -> int:
        accepted = 0
        for tx in transactions:
            self.metrics.submitted_tx += 1
            ok, _ = self.pool.submit(tx)
            if ok:
                accepted += 1
            else:
                self.metrics.rejected_tx += 1
                self.rejected_records.append(self.pool.rejected_records[-1])
        return accepted

    def _seal_batch(self) -> RollupBatch | None:
        if not self._pending_batch_txs:
            return None
        t0 = time.perf_counter_ns()
        txs = list(self._pending_batch_txs)
        post_root = self.coordinator.finalize_state_root()
        merkle = compute_merkle_root([t.tx_id for t in txs])
        raw = serialize_transactions_canonical(txs)
        comp = compress_payload(raw, level=self.compression_level, verify_roundtrip=False)
        self.metrics.total_compression_ns += comp.compression_time_ns
        self.metrics.total_uncompressed_bytes += comp.original_size
        self.metrics.total_compressed_bytes += comp.compressed_size

        batch = RollupBatch(
            batch_id="", sequence_number=self._next_seq,
            previous_batch_commitment=self._prev_commit,
            tx_ids=[t.tx_id for t in txs], tx_count=len(txs),
            merkle_root=merkle, pre_state_root=self._batch_pre_root,
            post_state_root=post_root,
            uncompressed_data_hash=comp.original_hash,
            compressed_payload_hash=comp.compressed_hash,
            uncompressed_size_bytes=comp.original_size,
            compressed_size_bytes=comp.compressed_size,
            compression_algorithm=comp.algorithm,
            created_wall_ns=t0,
            l2_exec_completed_wall_ns=time.perf_counter_ns(),
            compression_time_ns=comp.compression_time_ns,
        )
        comm = batch.seal()
        self.metrics.total_retained_da_bytes += self.da_store.store_payload(batch, comp.compressed_bytes)
        self.metrics.total_l1_submitted_bytes += batch.settlement_submission_bytes()
        self.batches.append(batch)
        self._prev_commit = comm
        self._batch_pre_root = post_root
        self._next_seq += 1
        self._pending_batch_txs.clear()
        self.metrics.total_batch_create_ns += time.perf_counter_ns() - t0
        return batch

    def execute_and_settle_all(self, flush_final: bool = True) -> dict[str, Any]:
        own_pool = self._external_pool is None and (self.config.parallel_signatures or self.config.parallel_state)
        pool = self._external_pool
        if own_pool:
            pool = ManagedWorkerPool(self.config.backend, self.config.workers)
            pool.start()
            self.worker_startup_ns += pool.startup_time_ns

        try:
            executor = pool.executor if pool is not None else None
            fc_addr = self.coordinator.state.fee_collector_address
            w_idx = 0
            canon_cursor = 0
            prev_writers: dict[str, int] = {}

            while self.pool.size > 0:
                w_txs: list[Transaction] = []
                for _ in range(self.config.window_size):
                    popped = self.pool.pop_next()
                    if popped is None:
                        break
                    w_txs.append(popped[0])
                if not w_txs:
                    break

                sig_backend = self.config.backend if self.config.parallel_signatures else ExecutionBackend.SEQUENTIAL
                sig_res, s_stats = verify_signatures_batch(
                    w_txs, backend=sig_backend,
                    workers=self.config.workers if self.config.parallel_signatures else 1,
                    chunk_size=self.config.chunk_size, executor=executor,
                    timeout_s=self.config.worker_timeout_s,
                    fallback_to_sequential=self.config.fallback_to_sequential,
                )
                self.metrics.total_sig_verify_ns += s_stats.wall_elapsed_ns
                if s_stats.fallback_triggered:
                    self.fallback_events += 1

                valid_txs: list[Transaction] = []
                for i, tx in enumerate(w_txs):
                    f_ok, f_reason = tx.validate_fields()
                    if not f_ok:
                        tx.status = TransactionStatus.REJECTED
                        tx.validation_result = f_reason
                        self.metrics.rejected_tx += 1
                        self.rejected_records.append({"tx_id": tx.tx_id, "reason": f_reason, "stage": "VALIDATION"})
                        continue
                    s_ok, s_reason = sig_res.get((i, tx.tx_id), (False, "MISSING_VERIFICATION_RESULT"))
                    if not s_ok:
                        tx.status = TransactionStatus.REJECTED
                        tx.validation_result = s_reason
                        self.metrics.rejected_tx += 1
                        self.rejected_records.append({"tx_id": tx.tx_id, "reason": s_reason, "stage": "SIGNATURE"})
                        continue
                    valid_txs.append(tx)

                if valid_txs:
                    if not self.config.parallel_state:
                        t_ex = time.perf_counter_ns()
                        for tx in valid_txs:
                            self.coordinator.flush_deferred_fees()
                            ok, reason = self.coordinator.state.apply_transaction(tx)
                            if not ok:
                                tx.status = TransactionStatus.REJECTED
                                tx.validation_result = reason
                                self.metrics.rejected_tx += 1
                                self.rejected_records.append({"tx_id": tx.tx_id, "reason": reason, "stage": "STATE"})
                                continue
                            tx.status = TransactionStatus.VALIDATED
                            self.metrics.valid_tx += 1
                            self.metrics.l2_executed_tx += 1
                            self._pending_batch_txs.append(tx)
                            if self.record_per_tx_details:
                                self.tx_records.append({"tx_id": tx.tx_id, "arrival_wall_ns": tx.arrival_wall_ns, "exec_end_ns": time.perf_counter_ns(), "l1_committed_wall_ns": None})
                            if len(self._pending_batch_txs) >= self.batch_capacity:
                                self._seal_batch()
                        self.metrics.total_execution_ns += time.perf_counter_ns() - t_ex
                    else:
                        tx_map = {canon_cursor + j: tx for j, tx in enumerate(valid_txs)}
                        dag, _, g_stats, prev_writers = build_dependency_graph(
                            valid_txs, fc_addr, window_index=w_idx, start_canonical_index=canon_cursor, cross_window_last_writers=prev_writers
                        )
                        self.total_graph_ns += g_stats.construction_time_ns
                        self.graph_stats.append(g_stats.to_dict())
                        sched = schedule_dag(dag, self.config.scheduler)
                        self.total_schedule_ns += sched.scheduling_time_ns
                        for stage in sched.stages:
                            snap = self.coordinator.read_snapshot_for_indices(stage, tx_map)
                            deltas, exec_ns, fb = execute_stage_deltas(
                                stage, tx_map, snap, self.coordinator.state._seen_tx_ids, fc_addr,
                                self.config.backend, executor, self.config.chunk_size, self.config.worker_timeout_s,
                            )
                            self.metrics.total_execution_ns += exec_ns
                            if fb:
                                self.fallback_events += 1
                            acc, rejs = self.coordinator.commit_deltas(deltas, tx_map, defer_fees=True)
                            self.metrics.rejected_tx += len(rejs)
                            self.rejected_records.extend(rejs)
                            for tx in acc:
                                self.metrics.valid_tx += 1
                                self.metrics.l2_executed_tx += 1
                                self._pending_batch_txs.append(tx)
                                if self.record_per_tx_details:
                                    self.tx_records.append({"tx_id": tx.tx_id, "arrival_wall_ns": tx.arrival_wall_ns, "exec_end_ns": time.perf_counter_ns(), "l1_committed_wall_ns": None})
                                if len(self._pending_batch_txs) >= self.batch_capacity:
                                    self._seal_batch()
                canon_cursor += len(w_txs)
                w_idx += 1

            self.coordinator.flush_deferred_fees()
            if flush_final and self._pending_batch_txs:
                self._seal_batch()

            settled = 0
            for batch in self.batches:
                ok, _, _ = self.settlement.submit_batch(batch, self.da_store, verify_payload_hash=True)
                if ok:
                    settled += 1
            if self.record_per_tx_details and settled > 0:
                tx_commit: dict[str, int] = {}
                for b in self.batches:
                    if b.l1_committed_wall_ns is not None:
                        for tid in b.tx_ids:
                            tx_commit[tid] = b.l1_committed_wall_ns
                for r in self.tx_records:
                    r["l1_committed_wall_ns"] = tx_commit.get(r["tx_id"])

            self.metrics.l1_batch_submissions = self.settlement.submission_count
            self.metrics.l1_settlement_records = len(self.settlement.records)
            self.metrics.l1_settled_tx = self.settlement.settled_tx_count
            self.metrics.total_settlement_verify_ns = self.settlement.total_verify_ns
            self.metrics.total_settlement_commit_ns = self.settlement.total_commit_ns
        finally:
            if own_pool and pool is not None:
                pool.shutdown()
                self.worker_shutdown_ns += pool.shutdown_time_ns

        return {
            "submitted_tx": self.metrics.submitted_tx,
            "l2_executed_tx": self.metrics.l2_executed_tx,
            "l1_settled_tx": self.metrics.l1_settled_tx,
            "rejected_tx": self.metrics.rejected_tx,
            "batches_created": len(self.batches),
            "batches_settled": len(self.settlement.records),
            "fallback_events": self.fallback_events,
            "reexecution_count": self.coordinator.reexecution_count,
        }

    def verify_integrity(self, run_audit: bool = False) -> tuple[bool, str]:
        self.coordinator.flush_deferred_fees()
        ok_c, r_c = self.settlement.verify_ledger_continuity()
        if not ok_c:
            return False, r_c
        if self.coordinator.state.compute_state_root() != self.settlement.settled_state_root:
            return False, "PENDING_L2_SETTLED_L1_STATE_MISMATCH"
        if not self.coordinator.state.verify_supply_conservation():
            return False, "SUPPLY_CONSERVATION_VIOLATED"
        if run_audit:
            ok_a, r_a, _ = self.settlement.audit_full_replay(self.batches, self.da_store)
            self.metrics.full_replay_audit_ns = self.settlement.last_audit_ns
            if not ok_a:
                return False, r_a
        return True, "OK"
