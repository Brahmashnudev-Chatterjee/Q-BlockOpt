"""Deterministic sequential Layer 2 off-chain sequencer (Group G2).

Executes transactions strictly sequentially with equivalent Ed25519 signature
verification and atomic state validation to Group G1. Does NOT use parallel
execution, multiprocessing, ML, or quantum optimisation.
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
from layer2.transaction_pool import Layer2TransactionPool


class SequentialSequencer:
    """Off-chain sequential Layer 2 sequencer producing compressed RollupBatches."""

    def __init__(
        self,
        initial_state: AccountState,
        batch_capacity: int = 100,
        compression_level: int | None = 6,
        pool_capacity: int = 200_000,
        record_per_tx_details: bool = True,
    ) -> None:
        if isinstance(batch_capacity, bool) or not isinstance(batch_capacity, int) or batch_capacity <= 0:
            raise ValueError(f"batch_capacity must be a positive int, got {batch_capacity!r}")
        self.batch_capacity: int = batch_capacity
        self.compression_level: int | None = compression_level
        self.record_per_tx_details: bool = record_per_tx_details

        self.state: AccountState = initial_state.clone()
        self.pool: Layer2TransactionPool = Layer2TransactionPool(max_capacity=pool_capacity)
        self.metrics: Layer2RunMetrics = Layer2RunMetrics()

        self._pending_batch_txs: list[Transaction] = []
        self._batch_pre_state_root: str = self.state.compute_state_root()
        self._batch_first_exec_ns: int | None = None
        self._prev_batch_commitment: str = GENESIS_BATCH_COMMITMENT
        self._next_seq: int = 0

        self.created_batches: list[RollupBatch] = []
        self.tx_records: list[dict[str, Any]] = []
        self.rejected_records: list[dict[str, Any]] = []
        self.total_mempool_wait_ns: int = 0

    def _record_rejection(self, tx: Transaction, stage: str, reason: str, wall_ns: int) -> None:
        tx.status = TransactionStatus.REJECTED
        tx.validation_result = reason
        self.metrics.rejected_tx += 1
        self.rejected_records.append(
            {
                "tx_id": tx.tx_id,
                "sender": tx.sender,
                "receiver": tx.receiver,
                "nonce": tx.nonce,
                "stage": stage,
                "reason": reason,
                "wall_ns": wall_ns,
                "arrival_sim_time": tx.arrival_sim_time,
            }
        )

    def submit_transaction(self, tx: Transaction) -> tuple[bool, str]:
        """Submit a transaction into the FIFO Layer 2 pool."""
        self.metrics.submitted_tx += 1
        ok, reason = self.pool.submit(tx)
        if not ok:
            self.metrics.rejected_tx += 1
            self.rejected_records.append(self.pool.rejected_records[-1])
        return ok, reason

    def submit_transactions(self, transactions: list[Transaction]) -> int:
        accepted = 0
        for tx in transactions:
            ok, _ = self.submit_transaction(tx)
            if ok:
                accepted += 1
        return accepted

    def _seal_pending_batch(self, da_store: LocalDataAvailabilityStore) -> RollupBatch | None:
        """Build, hash, compress, store payload, and seal one RollupBatch."""
        if not self._pending_batch_txs:
            return None

        t_batch_start = time.perf_counter_ns()
        txs = list(self._pending_batch_txs)
        tx_ids = [tx.tx_id for tx in txs]
        post_state_root = self.state.compute_state_root()

        # Merkle root computation timing
        t_m0 = time.perf_counter_ns()
        merkle_root = compute_merkle_root(tx_ids)
        self.metrics.total_merkle_ns += time.perf_counter_ns() - t_m0

        # Canonical serialization + lossless zlib compression (preserving signatures!)
        raw_bytes = serialize_transactions_canonical(txs)
        comp = compress_payload(raw_bytes, level=self.compression_level, verify_roundtrip=False)
        self.metrics.total_compression_ns += comp.compression_time_ns
        self.metrics.total_uncompressed_bytes += comp.original_size
        self.metrics.total_compressed_bytes += comp.compressed_size

        t_c0 = time.perf_counter_ns()
        l2_exec_done_ns = txs[-1].exec_end_ns or t_batch_start
        accum_ns = max(0, l2_exec_done_ns - (self._batch_first_exec_ns or l2_exec_done_ns))
        batch = RollupBatch(
            batch_id="",
            sequence_number=self._next_seq,
            previous_batch_commitment=self._prev_batch_commitment,
            tx_ids=tx_ids,
            tx_count=len(tx_ids),
            merkle_root=merkle_root,
            pre_state_root=self._batch_pre_state_root,
            post_state_root=post_state_root,
            uncompressed_data_hash=comp.original_hash,
            compressed_payload_hash=comp.compressed_hash,
            uncompressed_size_bytes=comp.original_size,
            compressed_size_bytes=comp.compressed_size,
            compression_algorithm=comp.algorithm,
            created_wall_ns=t_batch_start,
            l2_exec_completed_wall_ns=l2_exec_done_ns,
            batch_accumulation_ns=accum_ns,
            compression_time_ns=comp.compression_time_ns,
            decompression_time_ns=comp.decompression_time_ns,
        )
        commitment = batch.seal()
        self.metrics.total_commitment_ns += time.perf_counter_ns() - t_c0

        # Store complete compressed payload in local DA emulator
        stored_bytes = da_store.store_payload(batch, comp.compressed_bytes)
        self.metrics.total_retained_da_bytes += stored_bytes
        self.metrics.total_l1_submitted_bytes += batch.settlement_submission_bytes()

        self.created_batches.append(batch)
        self._prev_batch_commitment = commitment
        self._batch_pre_state_root = post_state_root
        self._next_seq += 1
        self._pending_batch_txs.clear()
        self._batch_first_exec_ns = None

        self.metrics.total_batch_create_ns += time.perf_counter_ns() - t_batch_start
        return batch

    def execute_next(self, da_store: LocalDataAvailabilityStore) -> tuple[bool, str, RollupBatch | None]:
        """Dequeue, validate, execute one transaction, and seal batch when full."""
        popped = self.pool.pop_next()
        if popped is None:
            return False, "POOL_EMPTY", None

        tx, wait_ns = popped
        self.total_mempool_wait_ns += wait_ns

        # 1. Field & hash validation
        t_val_start = time.perf_counter_ns()
        fields_ok, fields_reason = tx.validate_fields()
        if not fields_ok:
            self.metrics.total_validation_ns += time.perf_counter_ns() - t_val_start
            self._record_rejection(tx, "VALIDATION", fields_reason, time.perf_counter_ns())
            return False, fields_reason, None

        # 2. Ed25519 signature verification (strict parity with G1)
        t_sig_start = time.perf_counter_ns()
        sig_ok = tx.verify_signature()
        sig_ns = time.perf_counter_ns() - t_sig_start
        self.metrics.total_sig_verify_ns += sig_ns
        if not sig_ok:
            self.metrics.total_validation_ns += time.perf_counter_ns() - t_val_start
            self._record_rejection(tx, "SIGNATURE", "INVALID_SIGNATURE", time.perf_counter_ns())
            return False, "INVALID_SIGNATURE", None

        # 3. State validation (nonce, balance, replay protection)
        state_ok, state_reason = self.state.validate_transaction_state(tx)
        val_ns = time.perf_counter_ns() - t_val_start
        self.metrics.total_validation_ns += val_ns
        if not state_ok:
            self._record_rejection(tx, "STATE_VALIDATION", state_reason, time.perf_counter_ns())
            return False, state_reason, None

        tx.status = TransactionStatus.VALIDATED
        tx.validation_result = "OK"
        self.metrics.valid_tx += 1

        # 4. Atomic sequential Layer 2 state execution
        t_exec_start = time.perf_counter_ns()
        tx.exec_start_ns = t_exec_start
        applied, exec_reason = self.state.apply_transaction(tx)
        t_exec_end = time.perf_counter_ns()
        tx.exec_end_ns = t_exec_end
        exec_ns = t_exec_end - t_exec_start
        self.metrics.total_execution_ns += exec_ns
        if not applied:
            self._record_rejection(tx, "EXECUTION", exec_reason, t_exec_end)
            return False, exec_reason, None

        self.metrics.l2_executed_tx += 1
        if self._batch_first_exec_ns is None:
            self._batch_first_exec_ns = t_exec_start
        self._pending_batch_txs.append(tx)

        if self.record_per_tx_details:
            self.tx_records.append(
                {
                    "tx_id": tx.tx_id,
                    "arrival_sim_time": tx.arrival_sim_time,
                    "arrival_wall_ns": tx.arrival_wall_ns,
                    "mempool_wait_ns": wait_ns,
                    "sig_verify_ns": sig_ns,
                    "validation_ns": val_ns,
                    "execution_ns": exec_ns,
                    "exec_start_ns": t_exec_start,
                    "exec_end_ns": t_exec_end,
                    "batch_id": None,
                    "l1_committed_wall_ns": None,
                }
            )

        sealed_batch: RollupBatch | None = None
        if len(self._pending_batch_txs) >= self.batch_capacity:
            sealed_batch = self._seal_pending_batch(da_store)
            if sealed_batch is not None and self.record_per_tx_details:
                self._backfill_batch_id(sealed_batch)

        return True, "OK", sealed_batch

    def _backfill_batch_id(self, batch: RollupBatch) -> None:
        if not self.tx_records or batch.tx_count == 0:
            return
        start = max(0, len(self.tx_records) - batch.tx_count)
        for i in range(start, len(self.tx_records)):
            if self.tx_records[i]["batch_id"] is None:
                self.tx_records[i]["batch_id"] = batch.batch_id

    def drain_and_flush(
        self,
        da_store: LocalDataAvailabilityStore,
        flush_final: bool = True,
    ) -> list[RollupBatch]:
        """Execute all queued transactions and optionally flush a partial final batch."""
        produced: list[RollupBatch] = []
        while self.pool.size > 0:
            _, _, batch = self.execute_next(da_store)
            if batch is not None:
                produced.append(batch)
        if flush_final and self._pending_batch_txs:
            final_batch = self._seal_pending_batch(da_store)
            if final_batch is not None:
                if self.record_per_tx_details:
                    self._backfill_batch_id(final_batch)
                produced.append(final_batch)
        return produced
