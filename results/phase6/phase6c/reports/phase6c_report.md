# Q-BlockOpt — Phase 6C Report: Tuning, Ablation, Calibration & Robustness

**Generated UTC:** `2026-12-29T10:46:54.262535+00:00`  
> **Scope:** Development & Validation ONLY (`train=6,832`, `val=1,464`, `dev_stress=30000+`).  
> **Reserved Final Test / OOD Partitions:** UNTOUCHED (`{'test': True, 'ood_test': True, 'ood_multiclass': True}`).  
> **Quantum Models Trained:** NONE (`0`).  
> **Transparency Note:** Phase 6C.1/6C.2 artifacts were not previously present on HEAD `20a2db2`, so real tuning, matched subsets, 18-feature/ablation, and operational-label sensitivity were executed directly in this Phase 6C suite alongside all Phase 6C.3 experiments.

## 1. Probability Calibration (Conventions: Brier ∈ [0,2], 10-Bin Equal-Width ECE)

| Model | Calibration | Macro F1 | High Recall | ROC-AUC | Log Loss | Brier | ECE | Classwise ECE | Cal (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic_regression` | `uncalibrated` | 0.8783 | 0.8735 | 0.9756 | 0.2658 | 0.1609 | 0.0211 | 0.0307 | 0.000 |
| `logistic_regression` | `sigmoid` | 0.8694 | 0.8482 | 0.9704 | 0.4032 | 0.2236 | 0.1608 | 0.1153 | 0.370 |
| `logistic_regression` | `isotonic` | 0.8578 | 0.8813 | 0.9641 | 0.3503 | 0.2058 | 0.0624 | 0.0502 | 0.333 |
| `decision_tree` | `uncalibrated` | 0.8469 | 0.8502 | 0.8855 | 5.4164 | 0.3005 | 0.1503 | 0.1002 | 0.000 |
| `decision_tree` | `sigmoid` | 0.8805 | 0.9125 | 0.9581 | 0.3888 | 0.2002 | 0.1165 | 0.0871 | 0.177 |
| `decision_tree` | `isotonic` | 0.8805 | 0.9125 | 0.9581 | 0.3874 | 0.1998 | 0.1149 | 0.0863 | 0.140 |
| `random_forest` | `uncalibrated` | 0.8915 | 0.9416 | 0.9773 | 0.3195 | 0.1470 | 0.0165 | 0.0242 | 0.000 |
| `random_forest` | `sigmoid` | 0.8893 | 0.9241 | 0.9787 | 0.2599 | 0.1453 | 0.0394 | 0.0410 | 2.250 |
| `random_forest` | `isotonic` | 0.8934 | 0.9689 | 0.9797 | 0.2387 | 0.1471 | 0.0324 | 0.0318 | 2.239 |
| `svm_rbf` | `uncalibrated` | 0.8766 | 0.9689 | 0.9710 | null | null | null | null | 0.000 |
| `svm_rbf` | `sigmoid` | 0.8849 | 0.9553 | 0.9697 | 0.3064 | 0.1728 | 0.0835 | 0.0605 | 2.215 |
| `svm_rbf` | `isotonic` | 0.8866 | 0.9747 | 0.9745 | 0.2579 | 0.1570 | 0.0146 | 0.0203 | 2.240 |
| `gradient_boosting` | `uncalibrated` | 0.8947 | 0.9611 | 0.9774 | 0.2342 | 0.1445 | 0.0142 | 0.0199 | 0.000 |
| `gradient_boosting` | `sigmoid` | 0.8976 | 0.9553 | 0.9788 | 0.2352 | 0.1406 | 0.0330 | 0.0249 | 10.438 |
| `gradient_boosting` | `isotonic` | 0.8957 | 0.9708 | 0.9784 | 0.2577 | 0.1437 | 0.0310 | 0.0277 | 10.500 |
| `mlp_32_16` | `uncalibrated` | 0.8950 | 0.9689 | 0.9797 | 0.2205 | 0.1370 | 0.0144 | 0.0207 | 0.000 |
| `mlp_32_16` | `sigmoid` | 0.8925 | 0.9630 | 0.9795 | 0.2509 | 0.1412 | 0.0391 | 0.0323 | 15.562 |
| `mlp_32_16` | `isotonic` | 0.8942 | 0.9669 | 0.9790 | 0.2459 | 0.1386 | 0.0277 | 0.0254 | 15.754 |

## 2. Default vs Tuned Models (3-Fold StratifiedGroupKFold)

| Model | Candidates | CV Best Macro F1 | Default Val | Tuned Val | Delta | Best Params |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `logistic_regression` | 3 | 0.8560 | 0.8783 | **0.8906** | +0.0123 | `{"C": 10.0}` |
| `decision_tree` | 12 | 0.8783 | 0.8469 | **0.8922** | +0.0452 | `{"max_depth": 4, "min_samples_leaf": 10}` |
| `random_forest` | 12 | 0.8797 | 0.8915 | **0.8962** | +0.0048 | `{"n_estimators": 150, "max_depth": 8, "min_samples_leaf": 3}` |
| `svm_rbf` | 6 | 0.8541 | 0.8766 | **0.8914** | +0.0148 | `{"C": 5.0, "gamma": "scale"}` |
| `gradient_boosting` | 8 | 0.8776 | 0.8947 | **0.8974** | +0.0027 | `{"n_estimators": 100, "learning_rate": 0.1, "max_depth": 2}` |
| `mlp_32_16` | 4 | 0.8665 | 0.8950 | **0.8911** | -0.0040 | `{"hidden_layer_sizes": [32, 16], "alpha": 0.001}` |

## 3. Development Stress Shift (`seed 30000+`, NOT Final OOD)

| Model | Stress Macro F1 | Balanced Acc | High Recall |
| :--- | ---: | ---: | ---: |
| `gradient_boosting` | 0.9016 | 0.9018 | 0.9447 |
| `decision_tree` | 0.8754 | 0.8769 | 0.9648 |
| `logistic_regression` | 0.8332 | 0.8330 | 0.9070 |
| `random_forest` | 0.7247 | 0.7504 | 0.9472 |
| `mlp_32_16` | 0.7007 | 0.7144 | 0.9020 |
| `svm_rbf` | 0.6003 | 0.6464 | 0.9724 |

## 4. Paired Scenario-Level Bootstrap 95% CIs (1,000 Replicates, Holm-Bonferroni)

| Model A vs B | Diff (A−B) | 95% CI | Cohen's d | p (boot) | p (Holm) |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `mlp_32_16` vs `gradient_boosting` | +0.0004 | [-0.0095, +0.0099] | +0.133 | 0.9620 | 1.0000 |
| `mlp_32_16` vs `random_forest` | +0.0036 | [-0.0098, +0.0151] | -0.231 | 0.6160 | 1.0000 |
| `mlp_32_16` vs `logistic_regression` | +0.0168 | [-0.0053, +0.0454] | +0.026 | 0.1360 | 0.6800 |
| `mlp_32_16` vs `svm_rbf` | +0.0184 | [+0.0002, +0.0490] | +0.226 | 0.0380 | 0.2660 |
| `mlp_32_16` vs `decision_tree` | +0.0481 | [+0.0135, +0.0871] | +0.212 | 0.0120 | 0.0960 |
| `gradient_boosting` vs `logistic_regression` | +0.0164 | [-0.0022, +0.0378] | -0.231 | 0.0700 | 0.4200 |
| `random_forest` vs `logistic_regression` | +0.0132 | [-0.0099, +0.0417] | +0.122 | 0.2720 | 1.0000 |
| `svm_rbf` vs `logistic_regression` | -0.0016 | [-0.0347, +0.0328] | -0.128 | 0.8980 | 1.0000 |

## 5. Pareto Frontier & Development Recommendations

- Pareto-optimal models: **`['mlp_32_16', 'gradient_boosting', 'random_forest', 'logistic_regression', 'svm_rbf', 'decision_tree']`**
- **`general_congestion_prediction`:** `mlp_32_16` (val Macro F1=0.8950, High Recall=0.9689, 1.056 ms) — Highest development validation Macro F1 and strong high-congestion recall.
- **`kernel_counterpart_for_qsvm`:** `svm_rbf` (val Macro F1=0.8766, High Recall=0.9689, 1.023 ms) — Direct RBF-kernel classical counterpart to QSVM (with group-safe calibrated variant).
- **`neural_counterpart_for_vqc`:** `mlp_32_16` (val Macro F1=0.8950, High Recall=0.9689, 1.056 ms) — Compact (32,16) neural classical counterpart to the 6-qubit VQC.
- **`low_overhead_controller_inference`:** `mlp_32_16` (val Macro F1=0.8950, High Recall=0.9689, 1.056 ms) — Best validation Macro F1 within <=1.2 ms single-observation pipeline latency budget.
