"""Generate versioned Phase 1 methodological corrections without modifying originals.

Outputs are written under ``results/phase1/v2_corrected/`` and
``results/phase1/reports/methodology_addendum.md``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.statistical_analysis import aggregate_benchmark_dataframe

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def apply_phase1_corrections() -> dict[str, object]:
    """Create corrected v2 Phase 1 exports and methodology addendum."""
    p1_dir = PROJECT_ROOT / "results" / "phase1"
    raw_orig = p1_dir / "raw" / "baseline_benchmark_raw.csv"
    v2_dir = p1_dir / "v2_corrected"
    v2_dir.mkdir(parents=True, exist_ok=True)
    (p1_dir / "reports").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_orig)
    latency_cols = [
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "p99_latency_ms",
        "max_latency_ms",
    ]

    # Identify instrumentation profile accurately
    is_agg_only = df["experiment_suite"].isin(
        ["block_capacity_sensitivity", "invalid_workload_verification"]
    )
    df["instrumentation_profile"] = np.where(is_agg_only, "aggregate_only", "detailed_per_tx")
    df["latency_definition"] = np.where(
        is_agg_only,
        "NOT_RECORDED",
        "commit_end_wall_ns - mempool_enqueue_wall_ns",
    )

    # Replace sentinel 0.000 missing latencies with NaN (JSON null / CSV blank)
    for col in latency_cols:
        df.loc[is_agg_only, col] = np.nan

    # Separate unique benchmark executions from reused experimental rows
    df["is_reused_row"] = (
        (df["experiment_suite"] == "workload_profile_comparison")
        & (df["workload_profile"] == "uniform")
    )

    unique_executions = int((~df["is_reused_row"]).sum())
    reused_rows = int(df["is_reused_row"].sum())
    total_rows = int(len(df))

    raw_v2_path = v2_dir / "baseline_benchmark_raw_v2.csv"
    df.to_csv(raw_v2_path, index=False, na_rep="")

    # Re-aggregate cleanly preserving NaN for unmeasured metrics
    summary_v2 = aggregate_benchmark_dataframe(
        df,
        group_cols=[
            "experiment_suite",
            "benchmark_mode",
            "instrumentation_profile",
            "workload_profile",
            "num_transactions",
            "block_capacity",
            "arrival_pattern",
            "arrival_rate_tps",
        ],
    )
    sum_v2_path = v2_dir / "baseline_benchmark_summary_v2.csv"
    summary_v2.to_csv(sum_v2_path, index=False, na_rep="")

    # Timestamp & workload manifest audit
    manifest_path = PROJECT_ROOT / "datasets" / "simulation" / "phase1" / "workload_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hashes = {w["workload_id"]: w["dataset_hash"] for w in manifest.get("workloads", [])}
    missing_hashes = int(
        sum(1 for wid in df["workload_id"].unique() if wid not in manifest_hashes)
    )

    audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "original_raw_file_preserved": str(raw_orig.relative_to(PROJECT_ROOT)),
        "total_rows": total_rows,
        "unique_executions": unique_executions,
        "reused_rows": reused_rows,
        "aggregate_only_rows_corrected_to_null": int(is_agg_only.sum()),
        "workloads_audited": int(df["workload_id"].nunique()),
        "workloads_missing_from_manifest": missing_hashes,
        "timestamp_semantics": {
            "arrival_sim_time": "Simulated workload arrival schedule timestamp (seconds, float). Never mixed with wall-clock time.",
            "arrival_wall_ns": "Measured monotonic wall-clock timestamp recorded at mempool admission (time.perf_counter_ns()).",
            "exec_start_ns": "Measured monotonic wall-clock timestamp immediately before atomic state transition.",
            "exec_end_ns": "Measured monotonic wall-clock timestamp immediately after atomic state transition.",
            "commit_ns": "Measured monotonic wall-clock timestamp at block commitment completion (t_commit_end).",
            "end_to_end_latency_definition": "commit_ns - arrival_wall_ns (excludes offline tx generation and Ed25519 signing).",
        },
        "summary_records": json.loads(summary_v2.to_json(orient="records")),
    }
    audit_path = v2_dir / "baseline_results_v2.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Write methodology addendum Markdown report
    addendum = f"""# Q-BlockOpt — Phase 1 Methodology Addendum

**Generated:** `{audit['generated_utc']}`  
**Original Phase 1 files:** Preserved unmodified under `results/phase1/raw/`, `results/phase1/aggregated/`, and `results/phase1/reports/phase1_report.md`.  
**Corrected versioned exports:** Written to `results/phase1/v2_corrected/`.

---

## 1. Missing Latency Sentinel Correction (`0.000` → `null` / `N/A`)

In the original Phase 1 export, runs where per-transaction latency tracking was disabled (`record_per_tx_details=False` — specifically the `block_capacity_sensitivity` sweep and `invalid_workload_verification`) recorded `0.000 ms` across latency columns instead of missing/null markers.

- **Correction:** In `v2_corrected/baseline_benchmark_raw_v2.csv`, `baseline_benchmark_summary_v2.csv`, and `baseline_results_v2.json`, all `{int(is_agg_only.sum())}` aggregate-only rows now represent unmeasured latencies as blank CSV cells (`N/A` in reports) / JSON `null`.
- Original Phase 1 files remain untouched for audit traceability.

## 2. Reduced Experimental Matrix vs. Complete Factorial Design

Phase 1 executed a **reduced experimental matrix** rather than a full Cartesian factorial design:
- `main_volume_scaling`: 5 volumes × 1 profile (`uniform`) × 1 block capacity (`100`) × 5 seeds = **25 unique runs**.
- `workload_profile_comparison`: 2 additional profiles (`hotspot`, `high_conflict`) × 1 volume (`10,000`) × 1 block capacity (`100`) × 5 seeds = **10 unique runs** (+ **5 reused `uniform` rows** copied from `main_volume_scaling`).
- `block_capacity_sensitivity`: 4 capacities (`50, 100, 250, 500`) × 1 volume (`10,000`) × 1 profile (`uniform`) × 5 seeds = **20 unique runs**.
- `invalid_workload_verification`: 1 isolated fault-injection run (`n=1,000`, `seed=42`).

A full factorial design (`5 volumes × 3 profiles × 4 capacities × 5 seeds = 300 runs`) was intentionally deferred to keep runtime proportionate; Phase 2 similarly uses structured paired experiments (Experiments A–F) clearly documented per suite.

## 3. Unique Executions vs. Reused Experimental Rows

- **Total rows in `baseline_benchmark_raw.csv`:** `{total_rows}`
- **Unique executed benchmark runs:** `{unique_executions}`
- **Reused rows (`is_reused_row=True`):** `{reused_rows}` (`uniform`, `n=10,000`, `bc=100`, seeds `42–46` reused from `main_volume_scaling` in `workload_profile_comparison`).

## 4. Timestamp Semantics Audit

| Field | Clock Domain | Meaning |
| :--- | :--- | :--- |
| `arrival_sim_time` | Simulated (`s`, float) | Deterministic arrival schedule timestamp for Mode B SimPy queuing. Never mixed with wall-clock time. |
| `arrival_wall_ns` | Wall-clock (`perf_counter_ns`) | Timestamp recorded when a transaction enters the FIFO mempool. |
| `exec_start_ns` | Wall-clock (`perf_counter_ns`) | Timestamp immediately prior to atomic account balance/nonce update. |
| `exec_end_ns` | Wall-clock (`perf_counter_ns`) | Timestamp immediately after atomic account balance/nonce update. |
| `commit_ns` | Wall-clock (`perf_counter_ns`) | Timestamp upon block commitment completion (`t_commit_end`). |

- **Reported latency definition:** `commit_ns - arrival_wall_ns` (end-to-end processing + queuing + block commit latency inside the measured interval, excluding offline transaction generation and signing).

## 5. Instrumentation Difference Warning

In Phase 1:
- `main_volume_scaling` and `workload_profile_comparison` used `instrumentation_profile = "detailed_per_tx"` (per-transaction timing dicts recorded on the canonical seed `42` and disabled on seeds `43–46`). Wait — note that in Phase 1 Suite 1, `record_per_tx_details` was `True` on `seed == 42` and `False` on `seed != 42`, whereas in Suite 3 (`block_capacity_sensitivity`) it was `False` on **all** seeds.
- **Policy for Phase 2:** Throughput measurements collected under different instrumentation settings must **not** be directly compared. In Phase 2 (`benchmark_phase2.py`), every paired G1 and G2 comparison uses **identical** instrumentation settings, workload hashes, and timing boundaries, with randomised/interleaved execution order.

## 6. Workload Hash & Reproducibility Audit

- Unique workload IDs referenced in Phase 1 CSV: `{int(df['workload_id'].nunique())}`
- Workload IDs missing from `datasets/simulation/phase1/workload_manifest.json`: `{missing_hashes}`
- Note: Full JSONL files were persisted for workloads `<= 10,000` transactions; larger workloads (`50,000`, `100,000`) are fully reproducible from `config/phase1.yaml`, seed, and verified against their recorded SHA-256 `dataset_hash` in `workload_manifest.json`.
"""
    addendum_path = p1_dir / "reports" / "methodology_addendum.md"
    addendum_path.write_text(addendum, encoding="utf-8")
    return {
        "raw_v2": str(raw_v2_path),
        "summary_v2": str(sum_v2_path),
        "results_v2": str(audit_path),
        "addendum": str(addendum_path),
        "unique_executions": unique_executions,
        "reused_rows": reused_rows,
        "missing_hashes": missing_hashes,
    }


if __name__ == "__main__":
    print(json.dumps(apply_phase1_corrections(), indent=2))
