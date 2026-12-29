"""Windows-safe concurrent Ed25519 signature verifier (Sequential, Thread, Process).

Security invariants:
- Workers NEVER receive private keys.
- Workers receive immutable tuples:
  ``(canonical_index, tx_id, sender, payload_digest_hex, public_key_hex, signature_hex)``
- Every returned result is bound to ``(canonical_index, tx_id, payload_digest_hex)``.
  Stale or mismatched results are rejected and can never authorise modified transactions.
- Timeouts and worker exceptions are caught explicitly; optional safe fallback to
  sequential verification is logged and counted in ``VerificationStats``.
"""

from __future__ import annotations

from concurrent.futures import Executor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import hashlib
import time
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from blockchain.account import ADDRESS_HEX_LENGTH, ADDRESS_PREFIX
from blockchain.transaction import Transaction
from parallel.config import ExecutionBackend

# Immutable picklable task tuple (zero private keys, zero cryptography objects)
VerificationTask = tuple[int, str, str, str, str, str]
# Immutable result tuple: (canonical_index, tx_id, payload_digest_hex, is_valid, reason)
VerificationResult = tuple[int, str, str, bool, str]


def _verify_single_task(task: VerificationTask) -> VerificationResult:
    """Top-level picklable worker verifying one immutable Ed25519 signature task."""
    idx, tx_id, sender, payload_digest_hex, pub_hex, sig_hex = task
    if not pub_hex or not sig_hex:
        return (idx, tx_id, payload_digest_hex, False, "INVALID_SIGNATURE")
    if tx_id != payload_digest_hex:
        return (idx, tx_id, payload_digest_hex, False, "TX_HASH_MISMATCH")
    try:
        pub_raw = bytes.fromhex(pub_hex)
        if len(pub_raw) != 32:
            return (idx, tx_id, payload_digest_hex, False, "INVALID_SIGNATURE")
        derived_addr = f"{ADDRESS_PREFIX}{hashlib.sha256(pub_raw).hexdigest()[:ADDRESS_HEX_LENGTH]}"
        if derived_addr != sender:
            return (idx, tx_id, payload_digest_hex, False, "INVALID_SIGNATURE")
        sig_bytes = bytes.fromhex(sig_hex)
        if len(sig_bytes) != 64:
            return (idx, tx_id, payload_digest_hex, False, "INVALID_SIGNATURE")
        digest_bytes = bytes.fromhex(payload_digest_hex)
        pub_key = Ed25519PublicKey.from_public_bytes(pub_raw)
        pub_key.verify(sig_bytes, digest_bytes)
        return (idx, tx_id, payload_digest_hex, True, "OK")
    except (ValueError, InvalidSignature, TypeError):
        return (idx, tx_id, payload_digest_hex, False, "INVALID_SIGNATURE")


def _verify_chunk_worker(chunk: list[VerificationTask]) -> list[VerificationResult]:
    """Top-level picklable batch worker verifying a chunk of immutable tasks."""
    return [_verify_single_task(task) for task in chunk]


def build_verification_task(tx: Transaction, canonical_index: int) -> VerificationTask:
    """Extract an immutable, picklable verification task from a Transaction."""
    digest_hex = tx.compute_hash()
    return (
        canonical_index,
        tx.tx_id,
        tx.sender,
        digest_hex,
        tx.public_key_hex,
        tx.signature,
    )


def _chunk_tasks(tasks: list[VerificationTask], chunk_size: int) -> list[list[VerificationTask]]:
    size = max(1, int(chunk_size))
    return [tasks[i : i + size] for i in range(0, len(tasks), size)]


@dataclass
class VerificationBatchStats:
    """Measured timing and integrity diagnostics for one signature-verification pass."""

    backend: str
    workers: int
    chunk_size: int
    total_tasks: int
    valid_count: int
    invalid_count: int
    task_build_ns: int
    dispatch_and_ipc_ns: int
    wall_elapsed_ns: int
    fallback_triggered: bool = False
    fallback_reason: str | None = None

    @property
    def verifications_per_sec(self) -> float:
        s = self.wall_elapsed_ns / 1e9
        return self.total_tasks / s if s > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "workers": self.workers,
            "chunk_size": self.chunk_size,
            "total_tasks": self.total_tasks,
            "valid_count": self.valid_count,
            "invalid_count": self.invalid_count,
            "task_build_ms": round(self.task_build_ns / 1e6, 3),
            "dispatch_and_ipc_ms": round(self.dispatch_and_ipc_ns / 1e6, 3),
            "wall_elapsed_ms": round(self.wall_elapsed_ns / 1e6, 3),
            "verifications_per_sec": round(self.verifications_per_sec, 2),
            "fallback_triggered": self.fallback_triggered,
            "fallback_reason": self.fallback_reason,
        }


def verify_signatures_batch(
    transactions: list[Transaction],
    backend: ExecutionBackend = ExecutionBackend.SEQUENTIAL,
    workers: int = 1,
    chunk_size: int = 64,
    executor: Executor | None = None,
    timeout_s: float = 30.0,
    fallback_to_sequential: bool = True,
    simulate_worker_exception: bool = False,
) -> tuple[dict[tuple[int, str], tuple[bool, str]], VerificationBatchStats]:
    """Verify Ed25519 signatures for ``transactions`` and bind results to immutable IDs.

    Returns a dictionary keyed by ``(canonical_index, tx_id)`` -> ``(is_valid, reason)``.
    """
    t_wall_start = time.perf_counter_ns()
    t_build_start = t_wall_start
    tasks = [build_verification_task(tx, idx) for idx, tx in enumerate(transactions)]
    expected_digests = {(idx, tx_id): digest for idx, tx_id, _, digest, _, _ in tasks}
    task_build_ns = time.perf_counter_ns() - t_build_start

    fallback_triggered = False
    fallback_reason: str | None = None
    raw_results: list[VerificationResult] = []
    t_ipc_start = time.perf_counter_ns()

    effective_backend = backend
    if workers <= 1 or executor is None or backend == ExecutionBackend.SEQUENTIAL:
        effective_backend = ExecutionBackend.SEQUENTIAL
        raw_results = _verify_chunk_worker(tasks)
    else:
        try:
            if simulate_worker_exception:
                raise RuntimeError("SIMULATED_WORKER_EXCEPTION")
            chunks = _chunk_tasks(tasks, chunk_size)
            futures = [executor.submit(_verify_chunk_worker, ch) for ch in chunks]
            for fut in futures:
                raw_results.extend(fut.result(timeout=timeout_s))
        except (FuturesTimeoutError, Exception) as exc:
            if not fallback_to_sequential:
                raise
            fallback_triggered = True
            fallback_reason = f"{type(exc).__name__}: {exc}"
            effective_backend = ExecutionBackend.SEQUENTIAL
            raw_results = _verify_chunk_worker(tasks)

    dispatch_ipc_ns = time.perf_counter_ns() - t_ipc_start

    # Bind results strictly to (canonical_index, tx_id, payload_digest_hex)
    bound: dict[tuple[int, str], tuple[bool, str]] = {}
    valid_count = 0
    invalid_count = 0
    for idx, tx_id, digest, is_valid, reason in raw_results:
        expected = expected_digests.get((idx, tx_id))
        if expected is None or expected != digest:
            bound[(idx, tx_id)] = (False, "STALE_OR_MISMATCHED_VERIFICATION_RESULT")
            invalid_count += 1
        else:
            bound[(idx, tx_id)] = (bool(is_valid), str(reason))
            if is_valid:
                valid_count += 1
            else:
                invalid_count += 1

    # Ensure no transaction was silently dropped
    for (idx, tx_id) in expected_digests:
        if (idx, tx_id) not in bound:
            bound[(idx, tx_id)] = (False, "MISSING_VERIFICATION_RESULT")
            invalid_count += 1

    wall_elapsed_ns = time.perf_counter_ns() - t_wall_start
    stats = VerificationBatchStats(
        backend=effective_backend.value,
        workers=workers if effective_backend != ExecutionBackend.SEQUENTIAL else 1,
        chunk_size=chunk_size,
        total_tasks=len(tasks),
        valid_count=valid_count,
        invalid_count=invalid_count,
        task_build_ns=task_build_ns,
        dispatch_and_ipc_ns=dispatch_ipc_ns,
        wall_elapsed_ns=wall_elapsed_ns,
        fallback_triggered=fallback_triggered,
        fallback_reason=fallback_reason,
    )
    return bound, stats
