"""Configuration types and validated parameter container for Phase 3 parallel execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ExecutionBackend(str, Enum):
    """Execution backend used for parallel signature verification / tasks."""

    SEQUENTIAL = "sequential"
    THREAD = "thread"
    PROCESS = "process"


class ParallelStrategy(str, Enum):
    """Ablation strategies supported in G3 and G2_G3."""

    P0 = "P0"  # Sequential sig verify + sequential state execution
    P1 = "P1"  # Parallel sig verify + sequential state execution
    P2 = "P2"  # Sequential sig verify + dependency-aware parallel state execution
    P3 = "P3"  # Parallel sig verify + dependency-aware parallel state execution


class SchedulerStrategy(str, Enum):
    """Deterministic DAG scheduling policies (no ML)."""

    FIFO_READY = "fifo_ready"
    STAGE_BASED = "stage_based"
    CRITICAL_PATH_PRIORITY = "critical_path_priority"


class TimingProfile(str, Enum):
    """Timing boundary profile for parallel benchmarks."""

    COLD_START = "cold_start"
    STEADY_STATE = "steady_state"
    DETAILED_PROFILING = "detailed_profiling"


@dataclass(frozen=True)
class ParallelConfig:
    """Validated configuration controlling G3 and G2_G3 parallel engines."""

    workers: int = 4
    backend: ExecutionBackend = ExecutionBackend.THREAD
    strategy: ParallelStrategy = ParallelStrategy.P1
    scheduler: SchedulerStrategy = SchedulerStrategy.STAGE_BASED
    chunk_size: int = 64
    window_size: int = 500
    worker_timeout_s: float = 30.0
    timing_profile: TimingProfile = TimingProfile.COLD_START
    fallback_to_sequential: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.workers, bool) or self.workers < 1:
            raise ValueError(f"workers must be >= 1, got {self.workers!r}")
        if isinstance(self.chunk_size, bool) or self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size!r}")
        if isinstance(self.window_size, bool) or self.window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size!r}")
        if self.worker_timeout_s <= 0:
            raise ValueError(f"worker_timeout_s must be > 0, got {self.worker_timeout_s!r}")

    @property
    def parallel_signatures(self) -> bool:
        return self.strategy in (ParallelStrategy.P1, ParallelStrategy.P3) and self.workers > 1 and self.backend != ExecutionBackend.SEQUENTIAL

    @property
    def parallel_state(self) -> bool:
        return self.strategy in (ParallelStrategy.P2, ParallelStrategy.P3) and self.workers > 1 and self.backend != ExecutionBackend.SEQUENTIAL
