"""End-to-end deterministic Layer 2 rollup-inspired simulator (Group G2).

Scope disclaimer:
    This module simulates a single-sequencer rollup-inspired architecture with
    local data availability emulation and a simulated Layer 1 commitment ledger.
    It does NOT implement fraud proofs, validity/ZK proofs, decentralised
    sequencers, or production data availability guarantees.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from blockchain.state import AccountState
from blockchain.transaction import Transaction
from layer2.batch import RollupBatch
from layer2.data_availability import LocalDataAvailabilityStore
from layer2.sequencer import SequentialSequencer
from layer2.settlement import Layer1SettlementLedger


class Layer2Rollup:
    """Orchestrator connecting L2 pool -> sequencer -> DA store -> L1 settlement."""

    def __init__(
        self,
        initial_state: AccountState,
        batch_capacity: int = 100,
        compression_level: int | None = 6,
        pool_capacity: int = 200_000,
        da_storage_dir: Path | None = None,
        persist_da_to_disk: bool = False,
        record_per_tx_details: bool = True,
    ) -> None:
        self.batch_capacity = batch_capacity
        self.compression_level = compression_level
        self.genesis_state_snapshot = initial_state.snapshot()
        self.da_store = LocalDataAvailabilityStore(
            storage_dir=da_storage_dir,
            persist_to_disk=persist_da_to_disk,
        )
        self.sequencer = SequentialSequencer(
            initial_state=initial_state,
            batch_capacity=batch_capacity,
            compression_level=compression_level,
            pool_capacity=pool_capacity,
            record_per_tx_details=record_per_tx_details,
        )
        self.settlement = Layer1SettlementLedger(
            genesis_state_snapshot=self.genesis_state_snapshot,
        )
        self.batches: list[RollupBatch] = []

    def submit_transactions(self, transactions: list[Transaction]) -> int:
        return self.sequencer.submit_transactions(transactions)

    def execute_and_settle_all(
        self,
        flush_final: bool = True,
        verify_payload_on_settle: bool = True,
    ) -> dict[str, Any]:
        """Sequentially execute pool transactions, build batches, and settle on L1."""
        produced = self.sequencer.drain_and_flush(self.da_store, flush_final=flush_final)
        settled_count = 0
        rejected_count = 0
        batch_commit_map: dict[str, int] = {}

        for batch in produced:
            self.batches.append(batch)
            ok, _, rec = self.settlement.submit_batch(
                batch,
                self.da_store,
                verify_payload_hash=verify_payload_on_settle,
            )
            if ok and rec is not None:
                settled_count += 1
                batch_commit_map[batch.batch_id] = batch.l1_committed_wall_ns or rec.l1_committed_wall_ns
            else:
                rejected_count += 1

        # Backfill settlement timestamps onto per-tx latency records
        if self.sequencer.record_per_tx_details and batch_commit_map:
            for row in self.sequencer.tx_records:
                bid = row.get("batch_id")
                if bid in batch_commit_map:
                    row["l1_committed_wall_ns"] = batch_commit_map[bid]

        m = self.sequencer.metrics
        m.l1_batch_submissions = self.settlement.submission_count
        m.l1_settlement_records = len(self.settlement.records)
        m.l1_settled_tx = self.settlement.settled_tx_count
        m.total_settlement_verify_ns = self.settlement.total_verify_ns
        m.total_settlement_commit_ns = self.settlement.total_commit_ns

        return {
            "submitted_tx": m.submitted_tx,
            "l2_executed_tx": m.l2_executed_tx,
            "l1_settled_tx": m.l1_settled_tx,
            "rejected_tx": m.rejected_tx,
            "batches_created": len(produced),
            "batches_settled": settled_count,
            "batches_rejected": rejected_count,
            "pending_l2_vs_settled_l1_match": (
                self.sequencer.state.compute_state_root() == self.settlement.settled_state_root
            ),
        }

    def run_full_replay_audit(self) -> tuple[bool, str, AccountState | None]:
        """Execute separate full replay audit verifying every tx from genesis snapshot."""
        ok, reason, reconstructed = self.settlement.audit_full_replay(self.batches, self.da_store)
        self.sequencer.metrics.full_replay_audit_ns = self.settlement.last_audit_ns
        return ok, reason, reconstructed

    def verify_integrity(self, run_audit: bool = True) -> tuple[bool, str]:
        """Verify L1 commitment continuity, pending/settled state match, and optional audit."""
        ok_cont, cont_reason = self.settlement.verify_ledger_continuity()
        if not ok_cont:
            return False, cont_reason
        if self.sequencer.state.compute_state_root() != self.settlement.settled_state_root:
            return False, "PENDING_L2_SETTLED_L1_STATE_MISMATCH"
        if not self.sequencer.state.verify_supply_conservation():
            return False, "SUPPLY_CONSERVATION_VIOLATED"
        if run_audit:
            ok_aud, aud_reason, _ = self.run_full_replay_audit()
            if not ok_aud:
                return False, aud_reason
        return True, "OK"

    def execution_latencies_ns(self) -> list[int]:
        """End-to-end L2 execution latencies: ``exec_end_ns - arrival_wall_ns``."""
        out: list[int] = []
        for r in self.sequencer.tx_records:
            a = r.get("arrival_wall_ns")
            e = r.get("exec_end_ns")
            if a is not None and e is not None:
                out.append(max(0, int(e) - int(a)))
        return out

    def settlement_latencies_ns(self) -> list[int]:
        """End-to-end L1 settlement latencies: ``l1_committed_wall_ns - arrival_wall_ns``."""
        out: list[int] = []
        for r in self.sequencer.tx_records:
            a = r.get("arrival_wall_ns")
            c = r.get("l1_committed_wall_ns")
            if a is not None and c is not None:
                out.append(max(0, int(c) - int(a)))
        return out
