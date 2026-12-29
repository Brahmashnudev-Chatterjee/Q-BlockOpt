"""Persistent Windows-safe worker pool manager with parent+child resource tracking."""

from __future__ import annotations

from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
import os
import time
from typing import Any

import psutil

from parallel.config import ExecutionBackend


class ManagedWorkerPool:
    """Lifecycle wrapper around reusable ThreadPoolExecutor or spawn ProcessPoolExecutor."""

    def __init__(self, backend: ExecutionBackend, workers: int) -> None:
        self.backend = backend
        self.workers = max(1, int(workers))
        self.executor: Executor | None = None
        self.startup_time_ns: int = 0
        self.shutdown_time_ns: int = 0
        self._proc = psutil.Process(os.getpid())

    def start(self) -> Executor | None:
        """Create and warm up the underlying pool (idempotent)."""
        if self.executor is not None or self.backend == ExecutionBackend.SEQUENTIAL or self.workers <= 1:
            return self.executor
        t0 = time.perf_counter_ns()
        if self.backend == ExecutionBackend.THREAD:
            self.executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="qbo_worker")
        elif self.backend == ExecutionBackend.PROCESS:
            ctx = mp.get_context("spawn")
            self.executor = ProcessPoolExecutor(max_workers=self.workers, mp_context=ctx)
        else:
            raise ValueError(f"Unsupported backend: {self.backend!r}")
        self.startup_time_ns = time.perf_counter_ns() - t0
        return self.executor

    def sample_cpu_and_memory(self) -> dict[str, float]:
        """Sample parent process plus any live child worker processes.

        Note: Summed child RSS can double-count shared OS pages; reported
        separately from parent RSS for scientific honesty.
        """
        parent_cpu = self._proc.cpu_times()
        parent_cpu_s = float(parent_cpu.user + parent_cpu.system)
        parent_rss_mb = float(self._proc.memory_info().rss / (1024.0 * 1024.0))
        child_cpu_s = 0.0
        child_rss_mb = 0.0
        child_count = 0
        try:
            for child in self._proc.children(recursive=True):
                try:
                    ct = child.cpu_times()
                    child_cpu_s += float(ct.user + ct.system)
                    child_rss_mb += float(child.memory_info().rss / (1024.0 * 1024.0))
                    child_count += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        return {
            "parent_cpu_s": parent_cpu_s,
            "child_cpu_s": child_cpu_s,
            "aggregate_cpu_s": parent_cpu_s + child_cpu_s,
            "parent_rss_mb": parent_rss_mb,
            "child_rss_sum_mb": child_rss_mb,
            "child_count": float(child_count),
        }

    def shutdown(self) -> None:
        """Cleanly terminate worker pool and record shutdown wall-clock cost."""
        if self.executor is None:
            return
        t0 = time.perf_counter_ns()
        self.executor.shutdown(wait=True, cancel_futures=False)
        self.executor = None
        self.shutdown_time_ns = time.perf_counter_ns() - t0

    def __enter__(self) -> ManagedWorkerPool:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()
