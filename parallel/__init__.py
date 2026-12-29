"""Dependency-aware parallel transaction execution package (Groups G3 & G2_G3)."""

from parallel.config import ExecutionBackend, ParallelConfig, ParallelStrategy, SchedulerStrategy, TimingProfile
from parallel.conflict_detector import detect_conflict
from parallel.dependency_graph import DependencyGraphStats, build_dependency_graph, build_reference_dependency_graph
from parallel.executor import execute_stage_deltas
from parallel.metrics import amdahl_speedup, compute_efficiency, compute_speedup, estimate_parallel_fraction
from parallel.parallel_blockchain import ParallelBlockchain
from parallel.parallel_rollup import ParallelRollup
from parallel.read_write_sets import ReadWriteSet, extract_read_write_set
from parallel.scheduler import ScheduleResult, schedule_dag
from parallel.signature_verifier import VerificationBatchStats, verify_signatures_batch
from parallel.state_coordinator import DeterministicStateCoordinator
from parallel.state_delta import StateDelta
from parallel.worker_pool import ManagedWorkerPool

__all__ = [
    "DeterministicStateCoordinator",
    "DependencyGraphStats",
    "ExecutionBackend",
    "ManagedWorkerPool",
    "ParallelBlockchain",
    "ParallelConfig",
    "ParallelRollup",
    "ParallelStrategy",
    "ReadWriteSet",
    "ScheduleResult",
    "SchedulerStrategy",
    "StateDelta",
    "TimingProfile",
    "VerificationBatchStats",
    "amdahl_speedup",
    "build_dependency_graph",
    "build_reference_dependency_graph",
    "compute_efficiency",
    "compute_speedup",
    "detect_conflict",
    "estimate_parallel_fraction",
    "execute_stage_deltas",
    "extract_read_write_set",
    "schedule_dag",
    "verify_signatures_batch",
]
