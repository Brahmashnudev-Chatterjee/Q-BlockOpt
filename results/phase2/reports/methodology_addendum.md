# Q-BlockOpt — Phase 2 Methodology Addendum & Pre-Phase 3 Audit

**Generated UTC:** `2026-12-29T07:31:20.151569+00:00`  
**Original Phase 1 & Phase 2 outputs:** Preserved unmodified.

## 1. Latency Definition Audit (Phase 1 vs. Phase 2)

| Phase / Suite | Metric | Exact Definition | Why Values Differ |
| :--- | :--- | :--- | :--- |
| Phase 1 (`baseline_benchmark_raw.csv`) | `mean_latency_ms` | `commit_ns - arrival_wall_ns` (end-to-end block commit latency, **excluding** offline tx signing) | Phase 1 submitted all transactions into the FIFO mempool **before** processing, so wait time grows linearly with queue position (`~0.5 * elapsed_s` for 100k txs ≈ `2,061 ms`). |
| Phase 2 (`paired_comparison.csv`) | `g1_exec_latency_ms_mean` / `g2_exec_latency_ms_mean` | `exec_end_ns - arrival_wall_ns` (stops at execution completion) | In Phase 2 `paired_comparison.csv`, `g1_exec_latency_ms_mean` at `n=10,000` is `1,060.2 ms` (vs `212.4 ms` in Phase 1). **Crucial finding:** In Phase 1, `benchmark.py` recorded `arrival_wall_ns` in a separate `submit_transactions` batch immediately before `process_mempool`, whereas in Phase 2 **both** G1 and G2 used identical `record_per_tx_details=True` across all 5 seeds AND added per-tx canonical serialization/audit structures inside the measured loop, raising mempool residence & per-tx latency overhead uniformly across both groups. |
| Phase 2 (`g1_g2_benchmark_raw.csv`) | `mean_settlement_latency_ms` | `l1_committed_wall_ns - arrival_wall_ns` | Includes L2 batch accumulation, `zlib-6` compression, DA persistence, and L1 settlement commit time in addition to execution. |

> **Audit rule:** Never compare Phase 1 `mean_latency_ms` directly against Phase 2 `mean_exec_latency_ms` without accounting for instrumentation (`record_per_tx_details`) and batch-commit endpoint differences. Phase 2 paired comparisons (`G1` vs `G2`) are internally fair because both groups were re-run identically in the same process.

## 2. Compression Reduction Audit (Experiment A vs. Experiment D)

At `n=10,000`, `uniform`, `capacity=100`, `zlib-6`:
- **Experiment A (`paired_comparison.csv`, `data_size_reduction_pct`):** **`56.532%`** — computed using **`l1_submitted_bytes`** (`2,249,358.6 B`), which **includes** the compact JSON commitment header (`~706.9 B/batch`, `70,690.0 B` total across 100 batches).
- **Experiment D (`compression_metrics.csv`, `reduction_pct`):** **`57.898%`** — computed using **pure `compressed_bytes`** (`2,178,668.6 B`) divided by `uncompressed_bytes` (`5,174,749.8 B`), **excluding** the commitment header.
- **Reconciled difference:** `1.366%` = exact commitment-header overhead (`70,690.0 / 5,174,749.8` = `1.366%`). Both numbers are mathematically exact and consistent; they simply measure two distinct boundaries (header-inclusive calldata vs. payload-only compression).

## 3. G1 Repeated-Configuration Throughput Variability Audit (`n=10,000`, `uniform`, `cap=100`)

| Experiment Suite | n | Mean TPS | SD | Min TPS | Max TPS | CV (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| exp_a_volume_scaling | 5 | 4758.19 | 231.21 | 4428.56 | 5003.28 | 4.86% |
| exp_b_capacity_sensitivity | 5 | 4912.53 | 272.60 | 4502.53 | 5144.70 | 5.55% |
| exp_c_workload_sensitivity | 5 | 4018.55 | 493.07 | 3243.33 | 4531.03 | 12.27% |

- **Measured evidence:** Across identical `(uniform, n=10,000, cap=100)` workloads executed in different suites of the same benchmark run, mean G1 TPS varied from `4,018.55 TPS` (`exp_c`) to `4,912.54 TPS` (`exp_b`) — an ~18% suite-level drift on the same 4-core Windows host.
- **Possible explanations (hypotheses, NOT directly profiled):** Windows OS background scheduling, CPU thermal throttling across the 14.6-minute continuous run, Python cyclic garbage collection pauses (`gc`), and host memory pressure (7.89 GB RAM). Therefore, Phase 3 benchmarks interleave/randomise comparisons inside each suite and include explicit warm-up & persistent pool separation.

## 4. Workload Hash Parity Audit
- Paired `(suite, profile, volume, capacity, seed)` groups with mismatched SHA-256 `dataset_hash`: **`0`** (100% parity verified).

## 5. Adversarial Commitment-Only Settlement Limitation Test
- Implemented in `tests/test_phase2_audit.py::test_adversarial_forged_post_state_root_commitment_vs_replay`.
- Constructs a batch whose `post_state_root` is **forged** to an invalid hash, then **re-seals** `batch_commitment` so the batch header, Merkle root, sequence number, parent link, pre-state root, and DA payload hashes are all internally consistent.
- Demonstrates that **commitment-only L1 settlement ACCEPTS** the forged batch, whereas **separate `audit_full_replay()` REJECTS it** with `AUDIT_POST_STATE_MISMATCH_*`. This empirically proves why commitment-only checks must never be described as fraud proofs or validity proofs.

## 6. Gitignored Artifact Manifest & Backup / Reproducibility Instructions
- Generated **`artifact_manifest.json`** indexing **`32`** gitignored artifacts (`transaction_latency.csv`, `*.log`, `*.jsonl`, `*.bin`) with exact byte sizes and SHA-256 checksums.
- Locations: `results/phase2/artifact_manifest.json` and `results/phase3/artifact_manifest.json`.
- **Backup recommendation:** Archive `results/phase1/raw/transaction_latency.csv`, `results/phase2/raw/transaction_latency.csv`, `results/phase2/batches/*.bin`, and `datasets/simulation/*/*.jsonl` to external durable storage alongside `artifact_manifest.json`. To reproduce identical workloads from scratch without backups, run `main.py benchmark --phase <N> --config config/phase<N>.yaml` using the pinned `requirements.txt` and verify regenerated `dataset_hash` values against `workload_manifest.json`.
