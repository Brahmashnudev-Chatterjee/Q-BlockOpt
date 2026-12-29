"""Integration tests for workloads, benchmarks, stats, CLI, and Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
import pytest

from experiments.benchmark import run_mode_b_simpy_simulation, run_offline_benchmark
from experiments.statistical_analysis import aggregate_benchmark_dataframe, summarize_series
from experiments.workload_generator import (
    compute_dataset_hash,
    generate_synthetic_workload,
    load_workload_jsonl,
    save_workload_jsonl,
)
from main import main as cli_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_workload_reproducibility_and_persistence(tmp_path: Path) -> None:
    wl1 = generate_synthetic_workload(num_transactions=100, seed=42, profile="uniform", num_accounts=25)
    wl2 = generate_synthetic_workload(num_transactions=100, seed=42, profile="uniform", num_accounts=25)
    assert wl1.dataset_hash == wl2.dataset_hash
    assert wl1.is_synthetic is True

    path = save_workload_jsonl(wl1, tmp_path)
    loaded = load_workload_jsonl(path)
    assert len(loaded) == 100
    assert compute_dataset_hash(loaded) == wl1.dataset_hash


@pytest.mark.parametrize("profile", ("uniform", "hotspot", "high_conflict"))
def test_valid_workload_profiles_commit_all(profile: str) -> None:
    wl = generate_synthetic_workload(
        num_transactions=120,
        seed=42,
        profile=profile,
        num_accounts=40,
        arrival_pattern="bursty" if profile == "hotspot" else "constant",
    )
    row, tx_rows, blk_rows, rej_rows, _ = run_offline_benchmark(
        wl, block_capacity=50, experiment_suite="unit_test", sample_interval_s=0.02
    )
    assert row["submitted_tx"] == 120
    assert row["committed_tx"] == 120
    assert row["rejected_tx"] == 0
    assert row["total_blocks"] == 3
    assert row["integrity_ok"] is True
    assert row["supply_conserved"] is True
    assert len(tx_rows) == 120
    assert len(blk_rows) == 3
    assert len(rej_rows) == 0


def test_invalid_workload_rejects_faults_and_conserves_supply() -> None:
    wl = generate_synthetic_workload(
        num_transactions=100,
        seed=42,
        profile="invalid",
        num_accounts=30,
        invalid_ratios={
            "invalid_signature": 0.05,
            "insufficient_balance": 0.05,
            "invalid_nonce": 0.05,
            "duplicate_tx": 0.05,
        },
    )
    row, _, _, rej_rows, _ = run_offline_benchmark(
        wl, block_capacity=50, experiment_suite="invalid_test"
    )
    assert row["submitted_tx"] == 100
    assert row["rejected_tx"] >= 15
    assert row["committed_tx"] + row["rejected_tx"] == 100
    assert row["integrity_ok"] is True
    assert row["supply_conserved"] is True
    reasons = {r["reason"] for r in rej_rows}
    assert any("INVALID_SIGNATURE" in r for r in reasons)
    assert any("INSUFFICIENT_BALANCE" in r for r in reasons)
    assert any("INVALID_NONCE" in r for r in reasons)
    assert any("DUPLICATE" in r for r in reasons)


def test_mode_b_simpy_simulation_returns_simulated_label() -> None:
    arrivals = [i * 0.001 for i in range(50)]
    summary, trace = run_mode_b_simpy_simulation(
        arrival_times=arrivals,
        calibrated_service_time_s=0.0005,
        block_capacity=10,
    )
    assert summary["is_simulated"] is True
    assert summary["benchmark_mode"] == "simpy_arrival_simulation"
    assert summary["simulated_blocks"] == 5
    assert len(trace) == 100  # 50 arrive + 50 complete


def test_statistical_analysis_confidence_interval() -> None:
    import pandas as pd

    stats = summarize_series([100.0, 102.0, 98.0, 101.0, 99.0])
    assert stats["n_runs"] == 5
    assert stats["mean"] == 100.0
    assert stats["ci95_low"] < 100.0 < stats["ci95_high"]

    single = summarize_series([42.0])
    assert single["ci95_low"] is None and single["ci95_high"] is None

    df = pd.DataFrame(
        [
            {"experiment_suite": "s", "benchmark_mode": "m", "workload_profile": "uniform",
             "num_transactions": 100, "block_capacity": 50, "arrival_pattern": "constant",
             "arrival_rate_tps": 1000.0, "tps": 500.0, "integrity_ok": True, "supply_conserved": True},
            {"experiment_suite": "s", "benchmark_mode": "m", "workload_profile": "uniform",
             "num_transactions": 100, "block_capacity": 50, "arrival_pattern": "constant",
             "arrival_rate_tps": 1000.0, "tps": 520.0, "integrity_ok": True, "supply_conserved": True},
        ]
    )
    agg = aggregate_benchmark_dataframe(df)
    assert len(agg) == 1
    assert agg.loc[0, "tps_mean"] == 510.0
    assert bool(agg.loc[0, "all_integrity_ok"]) is True


def test_cli_simulate_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["simulate", "--transactions", "100", "--seed", "42", "--accounts", "25"])
    captured = capsys.readouterr()
    assert rc == 0
    assert '"integrity_ok": true' in captured.out
    assert '"supply_conserved": true' in captured.out


def test_dashboard_smoke_via_apptest() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=20)
    app.run()
    assert not app.exception
    assert len(app.title) >= 1
    assert "Q-BlockOpt" in app.title[0].value
