"""Phase 3 strengthening tests for conflict_detector, worker_pool, timeouts, and shutdown."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time

from parallel.config import ExecutionBackend
from parallel.conflict_detector import detect_conflict
from parallel.read_write_sets import ReadWriteSet
from parallel.signature_verifier import verify_signatures_batch
from parallel.worker_pool import ManagedWorkerPool
from experiments.workload_generator import generate_synthetic_workload


def test_conflict_detector_all_classes() -> None:
    r_only_a = ReadWriteSet("t1", 0, frozenset({"k1"}), frozenset())
    r_only_b = ReadWriteSet("t2", 1, frozenset({"k1"}), frozenset())
    assert detect_conflict(r_only_a, r_only_b) is None  # Read-read is independent

    w_a = ReadWriteSet("t1", 0, frozenset({"k1"}), frozenset({"k1"}))
    assert detect_conflict(w_a, r_only_b) == "RAW"
    assert detect_conflict(r_only_a, w_a) == "WAR"
    w_b = ReadWriteSet("t2", 1, frozenset(), frozenset({"k1"}))
    assert detect_conflict(w_a, w_b) == "WAW"

    fc_a = ReadWriteSet("t1", 0, frozenset({"fc"}), frozenset({"fc"}), touches_fee_collector_directly=True)
    fc_b = ReadWriteSet("t2", 1, frozenset({"fc"}), frozenset({"fc"}), touches_fee_collector_directly=True)
    assert detect_conflict(fc_a, fc_b) == "FEE_BARRIER"
    assert detect_conflict(r_only_a, fc_b) == "FEE_BARRIER"
    assert detect_conflict(fc_a, r_only_b) == "FEE_BARRIER"


def test_worker_pool_live_monitoring_and_clean_shutdown() -> None:
    with ManagedWorkerPool(ExecutionBackend.THREAD, 2) as pool:
        pool.start_live_monitoring(interval_s=0.02)
        time.sleep(0.06)
        stats = pool.stop_live_monitoring()
        assert stats["peak_parent_rss_mb"] is not None and stats["peak_parent_rss_mb"] > 0
        # Calling start again while alive is idempotent
        assert pool.start() is pool.executor
    assert pool.executor is None


def test_worker_pool_timeout_fallback_to_sequential() -> None:
    wl = generate_synthetic_workload(10, seed=42, num_accounts=10)
    with ThreadPoolExecutor(max_workers=1) as ex:
        res, stats = verify_signatures_batch(
            wl.transactions, ExecutionBackend.THREAD, 2, chunk_size=5,
            executor=ex, timeout_s=0.0000001, fallback_to_sequential=True,
        )
    assert len(res) == 10
    assert stats.valid_count == 10
