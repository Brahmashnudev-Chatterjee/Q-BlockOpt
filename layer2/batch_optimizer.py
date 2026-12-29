"""Deterministic offline batch-size configuration & sweep helper (NO ML).

ML-based adaptive batching is deferred to Phases 5-7. This module only
provides validated batch-size parameter configs and deterministic selection
from measured offline sweep results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SUPPORTED_BATCH_CAPACITIES = (50, 100, 250, 500, 1000)


@dataclass(frozen=True)
class FixedBatchConfig:
    """Deterministic fixed rollup batch configuration."""

    batch_capacity: int = 100
    compression_level: int | None = 6
    max_batch_wait_ms: float = 50.0

    def __post_init__(self) -> None:
        if self.batch_capacity <= 0:
            raise ValueError(f"batch_capacity must be positive, got {self.batch_capacity}")
        if self.max_batch_wait_ms <= 0:
            raise ValueError(f"max_batch_wait_ms must be positive, got {self.max_batch_wait_ms}")


def rank_measured_batch_configs(
    sweep_rows: list[dict[str, Any]],
    metric: str = "settlement_tps",
    maximize: bool = True,
) -> list[dict[str, Any]]:
    """Rank completed offline sweep rows strictly by a measured metric."""
    valid = [r for r in sweep_rows if r.get(metric) is not None]
    return sorted(valid, key=lambda r: float(r[metric]), reverse=maximize)
