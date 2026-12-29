"""Conventional single-node sequential blockchain simulator (G1 baseline).

Scope disclaimer:
    This module simulates a single-node account-based blockchain processing
    transactions strictly sequentially. It does NOT implement distributed
    consensus, peer-to-peer finality, or adversarial network security. It does
    NOT use multiprocessing, async I/O, Layer 2 batching, or ML scheduling.
"""

from __future__ import annotations

import time
from typing import Any

from blockchain.block import Block, GENESIS_PREVIOUS_HASH, create_genesis_block
from blockchain.mempool import Mempool
from blockchain.state import AccountState
from blockchain.transaction import Transaction, TransactionStatus


class Blockchain:
    """Sequential account-based blockchain research simulator (Group G1)."""

    def __init__(
        self,
        initial_state: AccountState | None = None,
        block_capacity: int = 100,
        mempool_capacity: int = 200_000,
        record_per_tx_details: bool = True,
        genesis_timestamp_ns: int = 0,
    ) -> None:
        if isinstance(block_capacity, bool) or not isinstance(block_capacity, int) or block_capacity <= 0:
            raise ValueError(f"block_capacity must be a positive int, got {block_capacity!r}")
        self.block_capacity: int = block_capacity
        self.record_per_tx_details: bool = record_per_tx_details

        self.state: AccountState = initial_state.clone() if initial_state is not None else AccountState()
        self.genesis_state_snapshot: dict[str, Any] = self.state.snapshot()
        self.mempool: Mempool = Mempool(max_capacity=mempool_capacity)

        genesis = create_genesis_block(
            state_root=self.state.compute_state_root(),
            timestamp_ns=genesis_timestamp_ns,
        )
        self.chain: list[Block] = [genesis]

        self._tx_index: dict[str, tuple[int, int]] = {}  # tx_id -> (block_index, tx_pos)
        self._block_hash_index: dict[str, int] = {genesis.block_hash: 0}
        self._pending_block_txs: list[Transaction] = []

        # Accounting counters
        self.submitted_count: int = 0
        self.valid_count: int = 0
        self.committed_count: int = 0
        self.rejected_records: list[dict[str, Any]] = []
        self.tx_records: list[dict[str, Any]] = []
        self.block_records: list[dict[str, Any]] = []

        # Separate wall-clock timing accumulators (nanoseconds)
        self.total_submit_ns: int = 0
        self.total_sig_verify_ns: int = 0
        self.total_validation_ns: int = 0
        self.total_execution_ns: int = 0
        self.total_block_create_ns: int = 0
        self.total_block_commit_ns: int = 0
        self.total_mempool_wait_ns: int = 0

    @property
    def latest_block(self) -> Block:
        """Return the most recently committed block."""
        return self.chain[-1]

    @property
    def rejected_count(self) -> int:
        """Total number of rejected transactions (mempool + validation/execution)."""
        return len(self.rejected_records)

    def _record_rejection(
        self,
        tx: Transaction,
        stage: str,
        reason: str,
        wall_ns: int,
    ) -> None:
        tx.status = TransactionStatus.REJECTED
        tx.validation_result = reason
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
        """Submit a transaction into the FIFO mempool and record submission timing."""
        t0 = time.perf_counter_ns()
        self.submitted_count += 1
        accepted, reason = self.mempool.add_transaction(tx, enqueue_wall_ns=t0)
        elapsed = time.perf_counter_ns() - t0
        self.total_submit_ns += elapsed
        if not accepted:
            self.rejected_records.append(self.mempool.rejected_records[-1])
        return accepted, reason

    def submit_transactions(self, transactions: list[Transaction]) -> int:
        """Submit a sequence of transactions sequentially in arrival order."""
        accepted_total = 0
        for tx in transactions:
            ok, _ = self.submit_transaction(tx)
            if ok:
                accepted_total += 1
        return accepted_total

    def _commit_pending_block(self) -> Block | None:
        """Build, hash, commit, and index a block from pending valid transactions."""
        if not self._pending_block_txs:
            return None

        t_create_start = time.perf_counter_ns()
        state_root = self.state.compute_state_root()
        block = Block(
            index=len(self.chain),
            previous_hash=self.latest_block.block_hash,
            timestamp_ns=t_create_start,
            transactions=list(self._pending_block_txs),
            state_root=state_root,
        )
        block.seal()
        t_create_end = time.perf_counter_ns()
        create_ns = t_create_end - t_create_start
        block.creation_time_ns = create_ns
        self.total_block_create_ns += create_ns

        t_commit_start = time.perf_counter_ns()
        self.chain.append(block)
        self._block_hash_index[block.block_hash] = block.index
        for pos, tx in enumerate(block.transactions):
            tx.status = TransactionStatus.COMMITTED
            tx.commit_ns = t_commit_start
            self._tx_index[tx.tx_id] = (block.index, pos)
            self.committed_count += 1
        self._pending_block_txs.clear()
        t_commit_end = time.perf_counter_ns()
        for tx in block.transactions:
            tx.commit_ns = t_commit_end
        commit_ns = t_commit_end - t_commit_start
        block.commit_time_ns = commit_ns
        self.total_block_commit_ns += commit_ns

        self.block_records.append(block.to_summary_dict())
        return block

    def process_next_transaction(self) -> tuple[bool, str, dict[str, Any] | None]:
        """Dequeue, validate, execute sequentially, and batch one transaction."""
        popped = self.mempool.pop_next()
        if popped is None:
            return False, "MEMPOOL_EMPTY", None

        tx, wait_ns = popped
        self.total_mempool_wait_ns += wait_ns

        # 1. Field & hash validation
        t_val_start = time.perf_counter_ns()
        fields_ok, fields_reason = tx.validate_fields()
        t_sig_ns = 0
        if not fields_ok:
            t_val_ns = time.perf_counter_ns() - t_val_start
            self.total_validation_ns += t_val_ns
            self._record_rejection(tx, "VALIDATION", fields_reason, time.perf_counter_ns())
            return False, fields_reason, None

        # 2. Ed25519 signature verification
        t_sig_start = time.perf_counter_ns()
        sig_ok = tx.verify_signature()
        t_sig_ns = time.perf_counter_ns() - t_sig_start
        self.total_sig_verify_ns += t_sig_ns
        if not sig_ok:
            t_val_ns = time.perf_counter_ns() - t_val_start
            self.total_validation_ns += t_val_ns
            self._record_rejection(tx, "SIGNATURE", "INVALID_SIGNATURE", time.perf_counter_ns())
            return False, "INVALID_SIGNATURE", None

        # 3. State precondition check (nonce, balance, replay)
        state_ok, state_reason = self.state.validate_transaction_state(tx)
        t_val_ns = time.perf_counter_ns() - t_val_start
        self.total_validation_ns += t_val_ns
        if not state_ok:
            self._record_rejection(tx, "STATE_VALIDATION", state_reason, time.perf_counter_ns())
            return False, state_reason, None

        tx.status = TransactionStatus.VALIDATED
        tx.validation_result = "OK"
        self.valid_count += 1

        # 4. Atomic sequential state execution
        t_exec_start = time.perf_counter_ns()
        tx.exec_start_ns = t_exec_start
        applied, exec_reason = self.state.apply_transaction(tx)
        t_exec_end = time.perf_counter_ns()
        tx.exec_end_ns = t_exec_end
        exec_ns = t_exec_end - t_exec_start
        self.total_execution_ns += exec_ns

        if not applied:
            self._record_rejection(tx, "EXECUTION", exec_reason, t_exec_end)
            return False, exec_reason, None

        self._pending_block_txs.append(tx)
        committed_block: Block | None = None
        if len(self._pending_block_txs) >= self.block_capacity:
            committed_block = self._commit_pending_block()

        rec: dict[str, Any] | None = None
        if self.record_per_tx_details:
            rec = {
                "tx_id": tx.tx_id,
                "arrival_sim_time": tx.arrival_sim_time,
                "mempool_wait_ns": wait_ns,
                "sig_verify_ns": t_sig_ns,
                "validation_ns": t_val_ns,
                "execution_ns": exec_ns,
                "arrival_wall_ns": tx.arrival_wall_ns,
                "exec_start_ns": t_exec_start,
                "exec_end_ns": t_exec_end,
                "commit_ns": None,  # Backfilled on block commit
                "block_index": None,
            }
            self.tx_records.append(rec)

        if committed_block is not None and self.record_per_tx_details:
            self._backfill_tx_commit_records(committed_block)

        return True, "OK", rec

    def _backfill_tx_commit_records(self, block: Block) -> None:
        """Fill commit timestamp and block index for recently committed tx records."""
        n = len(block.transactions)
        if n == 0 or not self.tx_records:
            return
        start = max(0, len(self.tx_records) - n)
        for i, tx in zip(range(start, len(self.tx_records)), block.transactions):
            if self.tx_records[i]["commit_ns"] is None:
                self.tx_records[i]["commit_ns"] = tx.commit_ns if tx.commit_ns is not None else block.timestamp_ns
                self.tx_records[i]["block_index"] = block.index

    def process_mempool(self, flush_final: bool = True) -> dict[str, int]:
        """Process all transactions currently queued in the mempool sequentially."""
        processed = 0
        succeeded = 0
        failed = 0
        while self.mempool.size > 0:
            ok, _, _ = self.process_next_transaction()
            processed += 1
            if ok:
                succeeded += 1
            else:
                failed += 1
        if flush_final and self._pending_block_txs:
            final_block = self._commit_pending_block()
            if final_block is not None and self.record_per_tx_details:
                self._backfill_tx_commit_records(final_block)
        return {
            "processed": processed,
            "succeeded": succeeded,
            "failed": failed,
            "committed_total": self.committed_count,
            "block_count": len(self.chain) - 1,  # Excluding genesis block
        }

    def lookup_transaction(self, tx_id: str) -> tuple[Block, Transaction] | None:
        """Look up a committed transaction and its containing block by tx_id."""
        pos = self._tx_index.get(tx_id)
        if pos is None:
            return None
        block_idx, tx_idx = pos
        block = self.chain[block_idx]
        return block, block.transactions[tx_idx]

    def lookup_block(self, index_or_hash: int | str) -> Block | None:
        """Look up a block by integer index or SHA-256 block hash."""
        if isinstance(index_or_hash, int):
            if 0 <= index_or_hash < len(self.chain):
                return self.chain[index_or_hash]
            return None
        idx = self._block_hash_index.get(index_or_hash)
        return self.chain[idx] if idx is not None else None

    def reconstruct_state_from_chain(self) -> AccountState:
        """Replay all committed blocks sequentially from the genesis state snapshot."""
        reconstructed = AccountState.from_snapshot(self.genesis_state_snapshot)
        for block in self.chain[1:]:
            for tx in block.transactions:
                ok, reason = reconstructed.apply_transaction(tx)
                if not ok:
                    raise RuntimeError(
                        f"State reconstruction failed at block {block.index}, tx {tx.tx_id}: {reason}"
                    )
        return reconstructed

    def verify_chain_integrity(self, verify_state_replay: bool = True) -> tuple[bool, str]:
        """Verify genesis block, block hashes, links, Merkle roots, and optional state replay."""
        if not self.chain:
            return False, "EMPTY_CHAIN"
        expected_prev = GENESIS_PREVIOUS_HASH
        for block in self.chain:
            # block.verify_integrity recomputes and checks the Merkle root over
            # all ordered block transactions, proving inclusion in O(k) time.
            ok, reason = block.verify_integrity(expected_previous_hash=expected_prev)
            if not ok:
                return False, f"BLOCK_{block.index}_{reason}"
            expected_prev = block.block_hash

        if verify_state_replay:
            reconstructed = self.reconstruct_state_from_chain()
            if reconstructed.compute_state_root() != self.state.compute_state_root():
                return False, "STATE_ROOT_REPLAY_MISMATCH"
            if not self.state.verify_supply_conservation():
                return False, "SUPPLY_CONSERVATION_VIOLATED"

        return True, "OK"

    def finalize_tx_latencies_ns(self) -> list[int]:
        """Compute end-to-end wall-clock commit latencies (ns) for committed transactions."""
        latencies: list[int] = []
        for rec in self.tx_records:
            arrival = rec.get("arrival_wall_ns")
            commit = rec.get("commit_ns")
            if arrival is not None and commit is not None:
                latencies.append(max(0, int(commit) - int(arrival)))
        return latencies
