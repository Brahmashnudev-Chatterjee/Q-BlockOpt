# Q-BlockOpt — Phase 3 Methodology Addendum & Pre-Phase 4 Audit

**Generated UTC:** `2026-12-29T08:22:13.331696+00:00`  
**Original Phase 3 results:** Preserved unmodified under `results/phase3/raw/` and `results/phase3/aggregated/`.  
**Corrected versioned exports:** Written under `results/phase3/v2_corrected/`.

---

## 1. Child-Process Resource Monitoring Correction

- In original Phase 3 benchmarks, child worker CPU and RSS were sampled **after** `pool.shutdown()` had already terminated child worker processes, producing `0.0` in `peak_child_rss_sum_mb` for `process` pool runs with `workers > 1`.
- **Corrections implemented:**
  1. `parallel/worker_pool.py` now supports continuous background live sampling (`start_live_monitoring()` / `stop_live_monitoring()`) while child worker processes are alive, returning `None` (JSON `null` / CSV blank) whenever no child processes are observed.
  2. In `v2_corrected/parallel_benchmark_raw_v2.csv` and `v2_corrected/worker_scaling_v2.csv`, all `0` post-shutdown `0.0` child RSS cells were converted to `null`/blank (`UNMEASURED_POST_SHUTDOWN`).

## 2. Transaction-Level Latency Export & Checkpoint Recovery

- Because original Phase 3 resumed Experiment A from `results/phase3/checkpoints/exp_a_checkpoint.csv`, `results/phase3/raw/transaction_latency.csv` retained only `2` bytes (empty headerless file). Run-level latency percentiles (`mean`, `median`, `p95`, `p99`) remain intact in `parallel_benchmark_raw.csv`.
- **Policy going forward:** Streaming CSV append writers in Phase 4 never overwrite completed transaction-level exports during checkpoint resume, and missing historical per-tx rows are never fabricated.

## 3. G2 & G2_G3 Batch Settlement Timestamp Audit

- Verified in `layer2/settlement.py` and `parallel/parallel_rollup.py`: `batch.l1_committed_wall_ns` is recorded immediately after each individual batch's atomic settlement commit inside `execute_and_settle_all()`.
- **Important nuance:** In offline Mode A (`Layer2Rollup` & `ParallelRollup`), `drain_and_flush()` executes and seals **all** batches before submitting them to `settlement.submit_batch()`, so `l1_committed_wall_ns` reflects actual L1 commit wall-clock time *per batch*, which occurs after batch-queue drainage. This explains why G2's `mean_latency_ms` (`23,929.6 ms` at `100k`) is close to total elapsed time (`24.78 s`) while G1's block-interleaved commit latency averages ~`0.5 * elapsed_s` (`10,512.7 ms`).

## 4. Mean Paired Speedup vs. Ratio of Group Means

- `worker_scaling.csv` reports **`mean(T1) / mean(Tp)`** (ratio of group means across `n=5` runs per worker count).
- `group_comparison.csv` reports **mean paired speedup** (`mean(T1_i / Tp_i)` across matched workload-hash seed pairs).
- Both are mathematically valid estimators; `v2_corrected/worker_scaling_v2.csv` explicitly tags `speedup_method` to prevent conflation.

## 5. Independent Pilot Selection Record

- Pilot run (`seed=99`, `n=2,000`, separate from evaluation seeds `42–46`):
  - `thread w=4 chunk=64`: `12,220.5 TPS` (**selected**)
  - `thread w=4 chunk=128`: `11,988.5 TPS`
  - `process w=4 chunk=64`: `2,370.2 TPS`
  - `process w=4 chunk=128`: `2,013.1 TPS`

## 6. Artifact Manifest Integrity Check

- Manifest: `results/phase3/artifact_manifest.json`
- Total indexed files: `32` | Verified intact: `32` | Missing: `0` | Mismatched: `0` | All OK: `True`.
