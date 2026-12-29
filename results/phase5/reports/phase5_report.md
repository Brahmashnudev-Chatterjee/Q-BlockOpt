# Q-BlockOpt — Phase 5 Report: ML Dataset Generation & Feature Engineering

**Generated UTC:** `2026-12-29T08:57:00.723538+00:00`  
> **Scope:** Strictly dataset generation, feature engineering, future congestion labelling,
> action-outcome evaluation, leakage auditing, and classical/quantum preprocessing.
> **ZERO classical ML or Quantum ML models were trained during Phase 5.**

## Dataset Targets vs. Achieved Counts

| Metric | Target | Achieved |
| :--- | ---: | ---: |
| Independent Scenarios | >= 150 | **180** |
| Congestion Prediction Rows (Dataset A) | >= 10,000 | **10,980** |
| Action-Outcome Rows (Dataset B) | >= 20,000 | **30,240** |
| Excluded Incomplete Trailing Windows | — | 180 |
| Pareto-Optimal Action Records | — | 15,153 |

## Split Breakdown (Scenario-Disjoint)

| Split | Scenarios | Rows |
| :--- | ---: | ---: |
| `ood_test` | 10 | 610 |
| `pilot` | 10 | 610 |
| `test` | 24 | 1,464 |
| `train` | 112 | 6,832 |
| `val` | 24 | 1,464 |

## Class Distribution (TRAIN-Only Quantile Thresholds)

| Class | Count | Percentage |
| :--- | ---: | ---: |
| `high` | 4,167 | 37.95% |
| `low` | 3,466 | 31.57% |
| `moderate` | 3,347 | 30.48% |

## Validation & Anti-Leakage Verification
- Congestion schema valid: `True` (errors: `[]`)
- Action-outcome schema valid: `True` (errors: `[]`)
- Leakage-free audit passed: **`True`** (leaked cols: `[]`, temporal violations: `0`, splits disjoint: `True`)
- Cleaning summary (Dataset A): `{'initial_rows': 10980, 'duplicates_removed': 0, 'non_finite_removed': 0, 'cleaned_rows': 10980}`
- Cleaning summary (Dataset B): `{'initial_rows': 30240, 'duplicates_removed': 0, 'non_finite_removed': 0, 'cleaned_rows': 30240}`
- Train-only congestion thresholds: `{'wait_scale': 5325.56933, 'growth_scale': 1464.8, 'low_max': 0.000686, 'high_min': 0.0055, 'w_wait': 0.6, 'w_growth': 0.4}`
- Quantum angle preprocessing: 6 features scaled to `[0, pi]` using train 1st–99th percentiles.
