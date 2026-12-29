"""Tests for sequential, thread, and spawn-process Ed25519 signature verification."""

from __future__ import annotations

from experiments.workload_generator import generate_synthetic_workload
from parallel.config import ExecutionBackend
from parallel.signature_verifier import verify_signatures_batch
from parallel.worker_pool import ManagedWorkerPool


def test_sequential_thread_process_verification_equivalence() -> None:
    wl = generate_synthetic_workload(60, seed=42, profile="invalid", num_accounts=25)
    seq_res, seq_st = verify_signatures_batch(wl.transactions, ExecutionBackend.SEQUENTIAL, workers=1)

    with ManagedWorkerPool(ExecutionBackend.THREAD, 2) as tpool:
        thr_res, thr_st = verify_signatures_batch(wl.transactions, ExecutionBackend.THREAD, 2, chunk_size=16, executor=tpool.executor)

    with ManagedWorkerPool(ExecutionBackend.PROCESS, 2) as ppool:
        prc_res, prc_st = verify_signatures_batch(wl.transactions, ExecutionBackend.PROCESS, 2, chunk_size=16, executor=ppool.executor)

    assert seq_res == thr_res == prc_res
    assert seq_st.invalid_count == thr_st.invalid_count == prc_st.invalid_count
    assert seq_st.invalid_count > 0
    assert thr_st.verifications_per_sec > 0
    assert not prc_st.fallback_triggered


def test_worker_exception_triggers_safe_sequential_fallback() -> None:
    wl = generate_synthetic_workload(30, seed=42, num_accounts=15)
    with ManagedWorkerPool(ExecutionBackend.THREAD, 2) as pool:
        res, stats = verify_signatures_batch(
            wl.transactions, ExecutionBackend.THREAD, 2, chunk_size=10,
            executor=pool.executor, simulate_worker_exception=True, fallback_to_sequential=True,
        )
    assert stats.fallback_triggered is True
    assert stats.valid_count == 30
    assert all(ok for ok, _ in res.values())
