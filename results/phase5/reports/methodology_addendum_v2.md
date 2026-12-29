# Q-BlockOpt — Phase 5 Methodology Addendum v2 & Phase 6A Dataset Audit

**Generated UTC:** `2026-12-29T09:52:11.599604+00:00`  
**Original Phase 0–5 artifacts:** Preserved unmodified.  
> **Scope:** Dataset audit, methodological corrections, surrogate validation against real Phase 1–4 simulators,
> operational SLA labelling, multi-class OOD generation, and nested training subset freezing.
> **ZERO classical ML or Quantum ML models were trained during Phase 6A.**

## 1. Phase 3 Historical Evidence Clarification

- The `1,000` per-transaction rows in `results/phase3/v2_corrected/transaction_latency_targeted_v2.csv` are **targeted rerun evidence** (`ProcessPoolExecutor(max_workers=2)`, `seed=42`), **NOT** recovery of the full historical Phase 3 latency export.
- Live child-process resource readings (`peak_parent_rss_mb=152.54`, `peak_child_rss_sum_mb=300.45`, `max_child_cpu_s=4.171875`) similarly represent a targeted rerun while workers were alive.

## 2. Dataset Audit & Partition Independence

- Registry SHA-256 hashes verified: **`True`**
- Congestion Dataset A rows: **`10,980`** across **`180`** scenarios
- Action-Outcome Dataset B rows: **`30,240`** across **`3,780`** unique pre-action states
- All independence & temporal causality checks passed: **`False`**
- `scenario_id`, `run_id`, `observation_id`, and counterfactual state keys have **zero** cross-split overlap across all splits.
- **Honest seed-stream finding:** `train`, `val`, `test`, `ood_test`, and `ood_multiclass` (`9000+`) have **zero** seed overlap across every pair. However, **`pilot__train` shares `16` raw integer seed values** because `config/phase5.yaml` assigned `pilot.seed_start=900` (10 scenarios, stride 17 → up to `1059`), overlapping `train.seed_start=1000`. Because `pilot` is **never** used in training, CV, or testing, train/val/test/OOD integrity is unaffected; this overlap is explicitly recorded in `leakage_report.json` rather than silently altering frozen Phase 5 splits.
- Workload profile category labels intentionally appear across splits so models generalise across unseen scenarios of each regime.
- The frozen `test` (24 scenarios, 1,464 rows), `ood_test` (10 scenarios, 610 rows), and `ood_multiclass` (24 scenarios, 1,464 rows) partitions are locked with SHA-256 hashes and **reserved** (never used for model selection).

## 3. Primary 6-Feature Alignment & CV Preprocessing Rule

- Existing 18-feature classical arrays in `results/phase5/splits/X_classical_*.npy` are preserved as an **extended-feature experiment**.
- Primary 6-feature classical & aligned quantum arrays live in `results/phase5/v2_corrected/six_feature/` with identical observation IDs, labels, and feature order: `transaction_arrival_rate`, `mempool_size`, `network_latency_ms`, `conflict_ratio`, `cpu_utilisation`, `bandwidth_utilisation`.
- **Cross-validation rule for Phase 6:** Fit `StandardScaler` and `QuantumAnglePreprocessor` separately inside **each training fold** — do NOT reuse the global train scaler during CV.

## 4. Label Sensitivity: Quantile vs Pilot-Calibrated Operational SLA

- Existing quantile labels preserved unchanged. Overall agreement: **`68.09%`**, Cohen's κ = **`0.5231`**.
- Operational rule (pilot-anchored, **no forced class balance**): LOW (`wait <= 25 ms AND growth <= 0`), HIGH (`wait >= 100 ms OR growth >= 100 txs`), MODERATE otherwise.
- Overall quantile counts: `{'high': 4167, 'low': 3466, 'moderate': 3347}`
- Overall operational counts: `{'low': 5782, 'high': 2981, 'moderate': 2217}`

## 5. Extreme OOD vs Additional Multi-Class OOD

- Original `ood_test` (`10` scenarios, `610` rows, 100% `high`) preserved as an **extreme stress test**.
- New independent `ood_multiclass` (`24` scenarios, `1,464` rows, seed family `9000+`) saved to `results/phase5/v2_corrected/ood_multiclass/`.
- `ood_multiclass` quantile classes: `{'moderate': 784, 'high': 384, 'low': 296}`
- `ood_multiclass` operational classes: `{'low': 847, 'high': 384, 'moderate': 233}`

## 6. Counterfactual Pre-Action States & Ledger vs Surrogate Distinction

- All pre-action states equivalent across 8 actions: **`True`** (inconsistent: `0`, action count mismatches: `0`).
- Pre-action state manifest SHA-256: `df03b71d183ec4da9944b206d4c0a13220c4da9e5ce9ac91a9c066f535a57c42`
- **Important:** Dataset B evaluates **surrogate feasibility equations**, NOT full Ed25519 ledger state-transition execution. Cryptographic state consistency is verified only in real Phase 1–4 simulator executions.

## 7. Surrogate Validation Against Real Phase 1–4 Simulators

- Real runs executed: `8` dev + `6` holdout (all integrity OK: `True`, supply conserved: `True`).
- Baseline **holdout** MAPE: TPS=`11.46%`, PropLatency=`57.54%`, Traffic/Unit=`91.29%`, Compression=`2.48%`, Delivery=`0.49%`.
- Dev-only recalibration triggered: **`True`**, scale factors: `{'tps_scale': 0.985, 'prop_scale': 1.8659, 'traffic_scale': 11.2129}`.
- Corrected **v2 holdout** MAPE: TPS=`12.78%`, PropLatency=`21.74%`, Traffic/Unit=`7.64%`.

## 8. Pareto Frontier Audit (15,153 Reported Rows)

- Recomputed per comparable `(scenario_id, window_id)` state (`3,780` states × 8 actions).
- Exact match vs reported flags: **`True`** (original=`15,153`, recomputed=`15,153`, mismatches=`0`).
- Mean frontier size: `4.009` / 8 actions (`50.11%`). 15,153 / 30,240 (50.11%) rows are non-dominated because 4 objectives (max TPS, max delivery, min latency, min traffic) are evaluated across only 8 discrete actions. A5_MAX_BATCH_Z9 is non-dominated in 100% of states (minimum traffic via zlib-9 + fanout=2), while A1_BAL_P1_Z1 is strictly dominated in 100% of states (0% Pareto-optimal).

## 9. Frozen Nested Training Subsets

- Strictly nested (`train_250 ⊂ train_500 ⊂ train_1000 ⊂ train_2000 ⊂ train`), scenario-diverse (all 112 train scenarios covered from 250 onward), recorded in `results/phase6/manifests/matched_subset_manifest.json`.
