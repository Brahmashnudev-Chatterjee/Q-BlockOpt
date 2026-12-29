"""Persistent Windows-safe worker pool manager with parent+child resource tracking."""

from __future__ import annotations

from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
import os
import threading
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
        self._mon_stop = threading.Event()
        self._mon_thread: threading.Thread | None = None
        self.live_samples: list[dict[str, float | None]] = []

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

    def _monitor_loop(self, interval_s: float) -> None:
        while not self._mon_stop.is_set():
            self.live_samples.append(self.sample_cpu_and_memory())
            self._mon_stop.wait(interval_s)

    def start_live_monitoring(self, interval_s: float = 0.05) -> None:
        """Sample parent + live child worker CPU/RSS continuously while workers run."""
        self.live_samples.clear()
        self._mon_stop.clear()
        self._mon_thread = threading.Thread(target=self._monitor_loop, args=(interval_s,), daemon=True)
        self._mon_thread.start()

    def stop_live_monitoring(self) -> dict[str, float | None]:
        """Stop live background monitoring and return peak metrics (None if unmeasured)."""
        self._mon_stop.set()
        if self._mon_thread is not None:
            self._mon_thread.join(timeout=2.0)
            self._mon_thread = None
        # Capture final sample if pool is still alive
        if not self.live_samples:
            self.live_samples.append(self.sample_cpu_and_memory())
        child_rss_vals = [s["child_rss_sum_mb"] for s in self.live_samples if s["child_rss_sum_mb"] is not None]
        child_cpu_vals = [s["child_cpu_s"] for s in self.live_samples if s["child_cpu_s"] is not None]
        parent_rss_vals = [float(s["parent_rss_mb"]) for s in self.live_samples if s["parent_rss_mb"] is not None]
        return {
            "peak_parent_rss_mb": max(parent_rss_vals) if parent_rss_vals else None,
            "peak_child_rss_sum_mb": max(child_rss_vals) if child_rss_vals else None,
            "max_child_cpu_s": max(child_cpu_vals) if child_cpu_vals else None,
            "sample_count": float(len(self.live_samples)),
        }

    def sample_cpu_and_memory(self) -> dict[str, float | None]:
        """Sample parent process plus any live child worker processes.

        Returns ``None`` for child metrics when no child worker processes are
        alive rather than conflating unmeasured child usage with zero.
        Note: Summed child RSS may double-count shared OS pages.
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
        has_children = child_count > 0
        return {
            "parent_cpu_s": parent_cpu_s,
            "child_cpu_s": child_cpu_s if has_children else None,
            "aggregate_cpu_s": (parent_cpu_s + child_cpu_s) if has_children else parent_cpu_s,
            "parent_rss_mb": parent_rss_mb,
            "child_rss_sum_mb": child_rss_mb if has_children else None,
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
