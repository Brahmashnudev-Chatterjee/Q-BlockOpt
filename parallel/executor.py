"""Stateless parallel execution of independent transactions over immutable snapshots.

Workers NEVER mutate authoritative blockchain state. Each task reads an
immutable snapshot tuple of ``(sender_balance, sender_nonce, receiver_balance,
already_seen)`` and emits a proposed ``StateDelta`` for the coordinator.
"""

from __future__ import annotations

from concurrent.futures import Executor
import threading
import time

from blockchain.transaction import Transaction
from parallel.config import ExecutionBackend
from parallel.state_delta import StateDelta


def _execute_tx_delta_task(
    task: tuple[int, str, str, str, int, int, int, int, int, int, bool, bool, bool]
) -> StateDelta:
    """Top-level picklable stateless execution function returning a proposed StateDelta."""
    t0 = time.perf_counter_ns()
    (
        idx, tx_id, sender, receiver, amount, fee, nonce,
        s_bal, s_nonce, r_bal, already_seen, is_self, touches_fc,
    ) = task
    worker_name = threading.current_thread().name

    if already_seen:
        return StateDelta(
            tx_id=tx_id, canonical_index=idx, sender=sender, receiver=receiver,
            sender_read_balance=s_bal, sender_read_nonce=s_nonce, receiver_read_balance=r_bal,
            sender_balance_delta=0, receiver_balance_delta=0, new_sender_nonce=s_nonce, fee_delta=0,
            outcome="REJECTED", rejection_reason="DUPLICATE_OR_REPLAY_TRANSACTION",
            execution_time_ns=time.perf_counter_ns() - t0, worker_id=worker_name,
            is_self_transfer=is_self, touches_fee_collector_directly=touches_fc,
        )
    if s_nonce < 0:
        return StateDelta(
            tx_id=tx_id, canonical_index=idx, sender=sender, receiver=receiver,
            sender_read_balance=s_bal, sender_read_nonce=s_nonce, receiver_read_balance=r_bal,
            sender_balance_delta=0, receiver_balance_delta=0, new_sender_nonce=s_nonce, fee_delta=0,
            outcome="REJECTED", rejection_reason="UNKNOWN_SENDER",
            execution_time_ns=time.perf_counter_ns() - t0, worker_id=worker_name,
            is_self_transfer=is_self, touches_fee_collector_directly=touches_fc,
        )
    if nonce != s_nonce:
        return StateDelta(
            tx_id=tx_id, canonical_index=idx, sender=sender, receiver=receiver,
            sender_read_balance=s_bal, sender_read_nonce=s_nonce, receiver_read_balance=r_bal,
            sender_balance_delta=0, receiver_balance_delta=0, new_sender_nonce=s_nonce, fee_delta=0,
            outcome="REJECTED", rejection_reason=f"INVALID_NONCE_EXPECTED_{s_nonce}_GOT_{nonce}",
            execution_time_ns=time.perf_counter_ns() - t0, worker_id=worker_name,
            is_self_transfer=is_self, touches_fee_collector_directly=touches_fc,
        )
    total_debit = amount + fee
    if s_bal < total_debit:
        return StateDelta(
            tx_id=tx_id, canonical_index=idx, sender=sender, receiver=receiver,
            sender_read_balance=s_bal, sender_read_nonce=s_nonce, receiver_read_balance=r_bal,
            sender_balance_delta=0, receiver_balance_delta=0, new_sender_nonce=s_nonce, fee_delta=0,
            outcome="REJECTED", rejection_reason="INSUFFICIENT_BALANCE",
            execution_time_ns=time.perf_counter_ns() - t0, worker_id=worker_name,
            is_self_transfer=is_self, touches_fee_collector_directly=touches_fc,
        )

    return StateDelta(
        tx_id=tx_id,
        canonical_index=idx,
        sender=sender,
        receiver=receiver,
        sender_read_balance=s_bal,
        sender_read_nonce=s_nonce,
        receiver_read_balance=r_bal,
        sender_balance_delta=-total_debit,
        receiver_balance_delta=amount,
        new_sender_nonce=s_nonce + 1,
        fee_delta=fee,
        outcome="VALID",
        rejection_reason="OK",
        execution_time_ns=time.perf_counter_ns() - t0,
        worker_id=worker_name,
        is_self_transfer=is_self,
        touches_fee_collector_directly=touches_fc,
    )


def _execute_delta_chunk(tasks: list[tuple]) -> list[StateDelta]:
    return [_execute_tx_delta_task(t) for t in tasks]


def execute_stage_deltas(
    stage_indices: list[int],
    tx_map: dict[int, Transaction],
    snapshot_reader: dict[str, tuple[int, int]],
    seen_tx_ids: set[str],
    fee_collector_address: str,
    backend: ExecutionBackend = ExecutionBackend.SEQUENTIAL,
    executor: Executor | None = None,
    chunk_size: int = 32,
    timeout_s: float = 30.0,
) -> tuple[list[StateDelta], int, bool]:
    """Produce proposed StateDeltas for one conflict-free scheduling stage.

    Returns ``(deltas, wall_elapsed_ns, fallback_triggered)``.
    """
    t0 = time.perf_counter_ns()
    tasks = []
    for idx in stage_indices:
        tx = tx_map[idx]
        s_info = snapshot_reader.get(tx.sender)
        s_bal, s_nonce = s_info if s_info is not None else (0, -1)
        r_info = snapshot_reader.get(tx.receiver)
        r_bal = r_info[0] if r_info is not None else 0
        tasks.append((
            idx, tx.tx_id, tx.sender, tx.receiver, tx.amount, tx.fee, tx.nonce,
            s_bal, s_nonce, r_bal, tx.tx_id in seen_tx_ids,
            tx.sender == tx.receiver,
            (tx.sender == fee_collector_address) or (tx.receiver == fee_collector_address),
        ))

    fallback = False
    deltas: list[StateDelta] = []
    if backend == ExecutionBackend.SEQUENTIAL or executor is None or len(tasks) <= 1:
        deltas = _execute_delta_chunk(tasks)
    else:
        try:
            chunks = [tasks[i : i + max(1, chunk_size)] for i in range(0, len(tasks), max(1, chunk_size))]
            futures = [executor.submit(_execute_delta_chunk, ch) for ch in chunks]
            for fut in futures:
                deltas.extend(fut.result(timeout=timeout_s))
        except Exception:
            fallback = True
            deltas = _execute_delta_chunk(tasks)

    return deltas, time.perf_counter_ns() - t0, fallback
