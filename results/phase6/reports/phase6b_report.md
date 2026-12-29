# Q-BlockOpt — Phase 6B Report: Classical Machine Learning Development

**Generated UTC:** `2026-12-29T10:08:28.227549+00:00`  
> **Scope:** Development & Validation ONLY (`train=6,832`, `val=1,464`).  
> **Reserved Test Partitions (`test`, `ood_test`, `ood_multiclass`):** UNTOUCHED.  
> **Quantum Models Trained:** NONE (`0`).

## 1. Pre-Training Corrections Summary

- Pilot/train integer seed overlap investigated: `16` raw seed values (`3` identical arrival traces).
- Remediated via independent `pilot_v2_indep` (`20000+` namespace, `0` overlaps with all existing splits, `610` rows) in `results/phase5/v2_corrected/pilot_v2_indep/`.
- Surrogate recalibration propagated using **exact unrounded dev multipliers** (`tps_scale=0.984997`, `prop_scale=1.865941`, `traffic_scale=11.212932`) into versioned `results/phase5/v2_corrected/surrogate_calibrated/action_outcome_dataset_v2.csv` (original Dataset B preserved untouched).
- Reserved test partition hashes untouched: `{'test': True, 'ood_test': True, 'ood_multiclass': True}`.

## 2. Validation Results — All 8 Predictors (Development / Validation Split)

| Model | Accuracy | Balanced Acc | Macro F1 | High Recall | MCC | ROC-AUC | Log Loss | Train (s) | Single Inf Med (ms) | Size (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlp_32_16` | 0.9003 | 0.8940 | **0.8950** | 0.9689 | 0.8564 | 0.9797 | 0.2205 | 3.459 | 1.0560 | 37.2 |
| `gradient_boosting` | 0.8996 | 0.8938 | **0.8947** | 0.9611 | 0.8537 | 0.9774 | 0.2342 | 5.325 | 1.6220 | 381.5 |
| `random_forest` | 0.8962 | 0.8907 | **0.8915** | 0.9416 | 0.8478 | 0.9773 | 0.3195 | 0.470 | 24.6594 | 10332.3 |
| `logistic_regression` | 0.8805 | 0.8782 | **0.8783** | 0.8735 | 0.8204 | 0.9756 | 0.2658 | 0.062 | 0.8436 | 2.0 |
| `svm_rbf` | 0.8825 | 0.8754 | **0.8766** | 0.9689 | 0.8320 | 0.9710 | null | 0.413 | 1.0230 | 171.6 |
| `causal_persistence` | 0.8695 | 0.8673 | **0.8678** | 0.8658 | 0.8040 | null | null | — | — | — |
| `decision_tree` | 0.8497 | 0.8462 | **0.8469** | 0.8502 | 0.7746 | 0.8855 | 5.4164 | 0.028 | 0.6159 | 121.4 |
| `dummy_majority` | 0.3511 | 0.3333 | **0.1732** | 1.0000 | 0.0000 | 0.5000 | 23.3890 | 0.001 | 0.0171 | 0.7 |

## 3. 5-Fold StratifiedGroupKFold CV Summary (Scenario-Disjoint Folds)

| Model | Mean Macro F1 | Std |
| :--- | ---: | ---: |
| `gradient_boosting` | 0.8727 | 0.0092 |
| `random_forest` | 0.8611 | 0.0250 |
| `mlp_32_16` | 0.8509 | 0.0300 |
| `decision_tree` | 0.8373 | 0.0358 |
| `svm_rbf` | 0.8342 | 0.0370 |
| `logistic_regression` | 0.8334 | 0.0386 |
| `dummy_majority` | 0.1654 | 0.0009 |

## 4. Causal Persistence & Convergence Notes
- Causal persistence stats (val): `{'causal_reused_predictions': 1440, 'fallback_first_window_predictions': 24}` (first window(s) per scenario fall back to train majority class until prior target horizon completes).
- Convergence / runtime warnings by model: `{'causal_persistence': 0, 'dummy_majority': 0, 'logistic_regression': 0, 'decision_tree': 0, 'random_forest': 0, 'svm_rbf': 6, 'gradient_boosting': 0, 'mlp_32_16': 0}`.
- Hardware/Software: `Windows-10-10.0.26200-SP0`, `Python 3.11.9`, `scikit-learn 1.9.1`, `4C/4T`, `7.89 GB RAM`.
