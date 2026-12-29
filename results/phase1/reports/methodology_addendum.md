# Q-BlockOpt — Phase 1 Methodology Addendum

**Generated:** `2026-12-29T07:02:36.295251+00:00`  
**Original Phase 1 files:** Preserved unmodified under `results/phase1/raw/`, `results/phase1/aggregated/`, and `results/phase1/reports/phase1_report.md`.  
**Corrected versioned exports:** Written to `results/phase1/v2_corrected/`.

---

## 1. Missing Latency Sentinel Correction (`0.000` → `null` / `N/A`)

In the original Phase 1 export, runs where per-transaction latency tracking was disabled (`record_per_tx_details=False` — specifically the `block_capacity_sensitivity` sweep and `invalid_workload_verification`) recorded `0.000 ms` across latency columns instead of missing/null markers.

- **Correction:** In `v2_corrected/baseline_benchmark_raw_v2.csv`, `baseline_benchmark_summary_v2.csv`, and `baseline_results_v2.json`, all `21` aggregate-only rows now represent unmeasured latencies as blank CSV cells (`N/A` in reports) / JSON `null`.
- Original Phase 1 files remain untouched for audit traceability.

## 2. Reduced Experimental Matrix vs. Complete Factorial Design

Phase 1 executed a **reduced experimental matrix** rather than a full Cartesian factorial design:
- `main_volume_scaling`: 5 volumes × 1 profile (`uniform`) × 1 block capacity (`100`) × 5 seeds = **25 unique runs**.
- `workload_profile_comparison`: 2 additional profiles (`hotspot`, `high_conflict`) × 1 volume (`10,000`) × 1 block capacity (`100`) × 5 seeds = **10 unique runs** (+ **5 reused `uniform` rows** copied from `main_volume_scaling`).
- `block_capacity_sensitivity`: 4 capacities (`50, 100, 250, 500`) × 1 volume (`10,000`) × 1 profile (`uniform`) × 5 seeds = **20 unique runs**.
- `invalid_workload_verification`: 1 isolated fault-injection run (`n=1,000`, `seed=42`).

A full factorial design (`5 volumes × 3 profiles × 4 capacities × 5 seeds = 300 runs`) was intentionally deferred to keep runtime proportionate; Phase 2 similarly uses structured paired experiments (Experiments A–F) clearly documented per suite.

## 3. Unique Executions vs. Reused Experimental Rows

- **Total rows in `baseline_benchmark_raw.csv`:** `61`
- **Unique executed benchmark runs:** `56`
- **Reused rows (`is_reused_row=True`):** `5` (`uniform`, `n=10,000`, `bc=100`, seeds `42–46` reused from `main_volume_scaling` in `workload_profile_comparison`).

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
- `main_volume_scaling` and `workload_profile_comparison` used `record_per_tx_details=True` on canonical `seed=42` and `record_per_tx_details=False` on `seeds 43–46`, whereas `block_capacity_sensitivity` and `invalid_workload_verification` used `record_per_tx_details=False` across **all** seeds.
- **Policy for Phase 2:** Throughput measurements collected under different instrumentation settings must **not** be directly compared. In Phase 2 (`benchmark_phase2.py`), every paired G1 and G2 comparison uses **identical** instrumentation settings, workload hashes, and timing boundaries, with randomised/interleaved execution order.

## 6. Workload Hash & Reproducibility Audit

- Unique workload IDs referenced in Phase 1 CSV: `36`
- Workload IDs missing from `datasets/simulation/phase1/workload_manifest.json`: `0`
- Note: Full JSONL files were persisted for workloads `<= 10,000` transactions; larger workloads (`50,000`, `100,000`) are fully reproducible from `config/phase1.yaml`, seed, and verified against their recorded SHA-256 `dataset_hash` in `workload_manifest.json`.
