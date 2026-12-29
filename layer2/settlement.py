"""Simulated Layer 1 settlement ledger for Q-BlockOpt Layer 2 batches (Group G2).

Scope disclaimer:
    This ledger performs deterministic **commitment-only** checks during batch
    settlement (sequence ordering, previous commitment link, pre-state root
    continuity, payload availability/hashes). These checks do NOT constitute
    fraud proofs or validity proofs. Full execution correctness is audited
    separately via ``audit_full_replay()`` using retained transaction payloads.
"""

from __future__ import annotations

import time
from typing import Any

from blockchain.state import AccountState
from layer2.batch import BatchStatus, GENESIS_BATCH_COMMITMENT, RollupBatch
from layer2.data_availability import LocalDataAvailabilityStore
from layer2.state_commitment import StateCommitmentRecord, verify_commitment_continuity


class Layer1SettlementLedger:
    """Atomic simulated Layer 1 ledger recording Layer 2 batch commitments."""

    def __init__(self, genesis_state_snapshot: dict[str, Any]) -> None:
        self.genesis_state_snapshot: dict[str, Any] = genesis_state_snapshot
        genesis_state = AccountState.from_snapshot(genesis_state_snapshot)
        self.genesis_state_root: str = genesis_state.compute_state_root()

        self.records: list[StateCommitmentRecord] = []
        self._accepted_batch_ids: set[str] = set()
        self._accepted_commitments: set[str] = set()
        self.rejected_batches: list[dict[str, Any]] = []
        self.submission_count: int = 0
        self.total_verify_ns: int = 0
        self.total_commit_ns: int = 0
        self.last_audit_ns: int | None = None

    @property
    def latest_record(self) -> StateCommitmentRecord | None:
        return self.records[-1] if self.records else None

    @property
    def settled_state_root(self) -> str:
        """Latest Layer 1 settled post-state root (or genesis state root if none)."""
        return self.latest_record.post_state_root if self.latest_record else self.genesis_state_root

    @property
    def settled_tx_count(self) -> int:
        return sum(r.tx_count for r in self.records)

    def _reject(self, batch: RollupBatch, reason: str, wall_ns: int) -> None:
        batch.status = BatchStatus.REJECTED
        self.rejected_batches.append(
            {
                "batch_id": batch.batch_id,
                "sequence_number": batch.sequence_number,
                "reason": reason,
                "wall_ns": wall_ns,
            }
        )

    def submit_batch(
        self,
        batch: RollupBatch,
        da_store: LocalDataAvailabilityStore,
        simulate_interruption: bool = False,
        verify_payload_hash: bool = True,
    ) -> tuple[bool, str, StateCommitmentRecord | None]:
        """Atomically verify and settle one rollup batch commitment on Layer 1.

        If verification fails or settlement is interrupted, no record is added
        and the settled state root remains unchanged.
        """
        t_sub = time.perf_counter_ns()
        batch.l1_submitted_wall_ns = t_sub
        batch.status = BatchStatus.SUBMITTED
        self.submission_count += 1

        t_ver_start = time.perf_counter_ns()
        # 1. Duplicate batch protection
        if batch.batch_id in self._accepted_batch_ids or batch.batch_commitment in self._accepted_commitments:
            self.total_verify_ns += time.perf_counter_ns() - t_ver_start
            self._reject(batch, "DUPLICATE_BATCH_SUBMISSION", time.perf_counter_ns())
            return False, "DUPLICATE_BATCH_SUBMISSION", None

        # 2. Batch commitment & Merkle root integrity
        ok_comm, comm_reason = batch.verify_commitment()
        if not ok_comm:
            self.total_verify_ns += time.perf_counter_ns() - t_ver_start
            self._reject(batch, comm_reason, time.perf_counter_ns())
            return False, comm_reason, None

        # 3. Sequence order, parent commitment, and pre-state root continuity
        ok_cont, cont_reason = verify_commitment_continuity(
            previous_record=self.latest_record,
            genesis_state_root=self.genesis_state_root,
            genesis_batch_commitment=GENESIS_BATCH_COMMITMENT,
            sequence_number=batch.sequence_number,
            previous_batch_commitment=batch.previous_batch_commitment,
            pre_state_root=batch.pre_state_root,
        )
        if not ok_cont:
            self.total_verify_ns += time.perf_counter_ns() - t_ver_start
            self._reject(batch, cont_reason, time.perf_counter_ns())
            return False, cont_reason, None

        # 4. Data availability & compressed/uncompressed payload hash verification
        if verify_payload_hash:
            ok_da, da_reason, _ = da_store.verify_and_reconstruct(batch)
            if not ok_da:
                self.total_verify_ns += time.perf_counter_ns() - t_ver_start
                self._reject(batch, da_reason, time.perf_counter_ns())
                return False, da_reason, None

        self.total_verify_ns += time.perf_counter_ns() - t_ver_start

        # Simulated interruption BEFORE atomic commit (rollback-safe: nothing mutated!)
        if simulate_interruption:
            self._reject(batch, "SETTLEMENT_INTERRUPTED", time.perf_counter_ns())
            return False, "SETTLEMENT_INTERRUPTED", None

        # 5. Atomic commit of StateCommitmentRecord
        t_com_start = time.perf_counter_ns()
        record = StateCommitmentRecord(
            settlement_index=len(self.records),
            batch_id=batch.batch_id,
            sequence_number=batch.sequence_number,
            previous_batch_commitment=batch.previous_batch_commitment,
            batch_commitment=batch.batch_commitment,
            pre_state_root=batch.pre_state_root,
            post_state_root=batch.post_state_root,
            tx_count=batch.tx_count,
            merkle_root=batch.merkle_root,
            uncompressed_size_bytes=batch.uncompressed_size_bytes,
            compressed_size_bytes=batch.compressed_size_bytes,
            settlement_submission_bytes=batch.settlement_submission_bytes(),
            l1_committed_wall_ns=t_com_start,
            verification_scope="COMMITMENT_ONLY",
        )
        self.records.append(record)
        self._accepted_batch_ids.add(batch.batch_id)
        self._accepted_commitments.add(batch.batch_commitment)
        batch.l1_committed_wall_ns = time.perf_counter_ns()
        batch.status = BatchStatus.SETTLED
        self.total_commit_ns += batch.l1_committed_wall_ns - t_com_start
        return True, "OK", record

    def audit_full_replay(
        self,
        batches: list[RollupBatch],
        da_store: LocalDataAvailabilityStore,
    ) -> tuple[bool, str, AccountState | None]:
        """Separately audit full execution correctness by replaying retained payloads.

        Reconstructs Layer 2 state from the genesis snapshot and verifies every
        batch's pre-state root, post-state root, Ed25519 signatures, and supply
        conservation. Audit time is recorded separately in ``self.last_audit_ns``.
        """
        t0 = time.perf_counter_ns()
        reconstructed = AccountState.from_snapshot(self.genesis_state_snapshot)
        batch_by_id = {b.batch_id: b for b in batches}

        for rec in self.records:
            batch = batch_by_id.get(rec.batch_id)
            if batch is None:
                self.last_audit_ns = time.perf_counter_ns() - t0
                return False, f"MISSING_BATCH_RECORD_{rec.batch_id}", None

            pre_root = reconstructed.compute_state_root()
            if pre_root != rec.pre_state_root:
                self.last_audit_ns = time.perf_counter_ns() - t0
                return False, f"AUDIT_PRE_STATE_MISMATCH_{rec.batch_id}", None

            ok_da, da_reason, txs = da_store.verify_and_reconstruct(batch)
            if not ok_da or txs is None:
                self.last_audit_ns = time.perf_counter_ns() - t0
                return False, f"AUDIT_DA_FAILED_{rec.batch_id}_{da_reason}", None

            for tx in txs:
                ok_int, int_reason = tx.verify_integrity()
                if not ok_int:
                    self.last_audit_ns = time.perf_counter_ns() - t0
                    return False, f"AUDIT_TX_INVALID_{tx.tx_id}_{int_reason}", None
                ok_app, app_reason = reconstructed.apply_transaction(tx)
                if not ok_app:
                    self.last_audit_ns = time.perf_counter_ns() - t0
                    return False, f"AUDIT_EXEC_FAILED_{tx.tx_id}_{app_reason}", None

            post_root = reconstructed.compute_state_root()
            if post_root != rec.post_state_root:
                self.last_audit_ns = time.perf_counter_ns() - t0
                return False, f"AUDIT_POST_STATE_MISMATCH_{rec.batch_id}", None

        if not reconstructed.verify_supply_conservation():
            self.last_audit_ns = time.perf_counter_ns() - t0
            return False, "AUDIT_SUPPLY_CONSERVATION_VIOLATED", None

        self.last_audit_ns = time.perf_counter_ns() - t0
        return True, "OK", reconstructed

    def verify_ledger_continuity(self) -> tuple[bool, str]:
        """Verify commitment chain continuity across all settled records."""
        prev: StateCommitmentRecord | None = None
        for idx, rec in enumerate(self.records):
            if rec.settlement_index != idx:
                return False, f"SETTLEMENT_INDEX_GAP_{idx}"
            ok, reason = verify_commitment_continuity(
                previous_record=prev,
                genesis_state_root=self.genesis_state_root,
                genesis_batch_commitment=GENESIS_BATCH_COMMITMENT,
                sequence_number=rec.sequence_number,
                previous_batch_commitment=rec.previous_batch_commitment,
                pre_state_root=rec.pre_state_root,
            )
            if not ok:
                return False, reason
            prev = rec
        return True, "OK"
