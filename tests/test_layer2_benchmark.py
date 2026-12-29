"""Integration tests for Phase 2 paired benchmarking, stats, Mode B, and CLI."""

from __future__ import annotations

import pandas as pd
import pytest

from experiments.benchmark_phase2 import (
    run_g1_matched,
    run_g2_matched,
    run_mode_b_rollup_simulation,
)
from experiments.comparative_analysis import compute_paired_comparison
from experiments.workload_generator import generate_synthetic_workload
from main import main as cli_main


def test_paired_g1_g2_matched_benchmarks_and_stats() -> None:
    wl = generate_synthetic_workload(100, seed=42, profile="uniform", num_accounts=30)
    g1_row, _, _ = run_g1_matched(wl, capacity=50, mempool_capacity=500, suite="exp_a_volume_scaling")
    g2_row, _, blks, sets, _, _ = run_g2_matched(
        wl, capacity=50, compression_level=6, mempool_capacity=500, suite="exp_a_volume_scaling", run_audit=True
    )
    assert g1_row["dataset_hash"] == g2_row["dataset_hash"]
    assert g1_row["state_root"] == g2_row["state_root"]
    assert g1_row["supply_conserved"] and g2_row["supply_conserved"]
    assert g2_row["full_replay_audit_ms"] is not None
    assert len(blks) == len(sets) == 2

    df = pd.DataFrame([g1_row, g2_row])
    paired = compute_paired_comparison(df)
    assert len(paired) == 1
    assert bool(paired.loc[0, "all_states_equal"]) is True
    assert paired.loc[0, "data_size_reduction_pct"] > 0.0


def test_mode_b_rollup_simpy_simulation() -> None:
    arrivals = [i * 0.0005 for i in range(60)]
    summary, trace = run_mode_b_rollup_simulation(
        arrival_times=arrivals,
        exec_service_time_s=0.0002,
        l1_settlement_service_s=0.002,
        batch_capacity=20,
        max_batch_wait_ms=50.0,
    )
    assert summary["is_simulated"] is True
    assert summary["group"] == "G2"
    assert summary["batches_submitted"] >= 3
    assert len(trace) > 0


def test_cli_simulate_g2_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["simulate", "--group", "G2", "--transactions", "100", "--batch-size", "50", "--seed", "42", "--accounts", "25"])
    out = capsys.readouterr().out
    assert rc == 0
    assert '"integrity_ok": true' in out
    assert '"supply_conserved": true' in out
