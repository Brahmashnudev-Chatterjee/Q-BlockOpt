"""Tests for Phase 3 benchmark helpers, Amdahl metrics, and CLI commands."""

from __future__ import annotations

import pytest

from experiments.benchmark_phase3 import generate_conflict_controlled_workload
from main import main as cli_main
from parallel.metrics import amdahl_speedup, compute_efficiency, compute_speedup, estimate_parallel_fraction


def test_amdahl_and_speedup_math() -> None:
    assert compute_speedup(10.0, 5.0) == 2.0
    assert compute_efficiency(2.0, 4) == 0.5
    assert round(amdahl_speedup(0.8, 4), 4) == 2.5
    assert estimate_parallel_fraction(80.0, 100.0) == 0.8


def test_conflict_controlled_workload_generator() -> None:
    wl0 = generate_conflict_controlled_workload(100, target_conflict_pct=0.0, seed=42)
    wl90 = generate_conflict_controlled_workload(100, target_conflict_pct=90.0, seed=42)
    assert wl0.num_transactions == wl90.num_transactions == 100
    assert wl0.dataset_hash != wl90.dataset_hash


def test_cli_simulate_g3_and_g2_g3(capsys: pytest.CaptureFixture[str]) -> None:
    rc1 = cli_main(["simulate", "--group", "G3", "--transactions", "80", "--workers", "2", "--strategy", "P1", "--backend", "thread", "--accounts", "25"])
    out1 = capsys.readouterr().out
    assert rc1 == 0 and '"integrity_ok": true' in out1

    rc2 = cli_main(["simulate", "--group", "G2_G3", "--transactions", "80", "--workers", "2", "--batch-size", "40", "--accounts", "25"])
    out2 = capsys.readouterr().out
    assert rc2 == 0 and '"integrity_ok": true' in out2
