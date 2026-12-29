# Q-BlockOpt

**Quantum Machine Learning-Based Optimisation of Blockchain Transaction Processing Through Adaptive Layer 2 Rollups, Parallel Transaction Execution and Network Communication**

---

## Project Status

- **Phase 0:** Environment setup (`Python 3.11.9` 64-bit, `.venv`).
- **Phase 1 (G1):** Sequential blockchain baseline (v2 corrected).
- **Phase 2 (G2):** Layer 2 rollup-inspired batching & lossless `zlib` compression (audited + adversarial test).
- **Phase 3 (G3 / G2_G3):** Dependency-aware parallel execution (v2 corrected + manifest check).
- **Phase 4 (G4 / G5):** Discrete-event P2P network communication optimisation (`N0–N4`), integrated 6-group comparison (`G1–G5`), and causal ML observation-window feature logging (v2 corrected with exact payload sizing and Pareto frontier analysis).
- **Phase 5–6A (Datasets & Audit):** Stratified reproducible ML datasets, audit, `pilot_v2_indep` independent seed namespace (`20000+`), dev-calibrated Dataset B v2 surrogate propagation, operational SLA labels, `ood_multiclass`, and nested frozen training subsets.
- **Phase 6B (Classical ML Development):** 2 reference baselines (`dummy_majority`, `causal_persistence`) + 6 principal classical models (`logistic_regression`, `decision_tree`, `random_forest`, `svm_rbf`, `gradient_boosting`, `mlp_32_16`) evaluated with 5-fold `StratifiedGroupKFold` CV and validation split ONLY. **Reserved test sets untouched; ZERO quantum models trained.**
- **Phase 6C (Tuning, Ablation, Calibration & Robustness):** Real grouped hyperparameter tuning, nested matched subsets, 18-feature ablation, operational-label sensitivity, group-safe sigmoid/isotonic calibration (incl. SVM), noise/missing/delayed robustness, `30000+` dev stress shift, 1,000-replicate scenario bootstrap CIs, and Pareto recommendations. **Reserved test/OOD untouched; ZERO quantum models trained.**

## Key Phase 6C Commands (Windows, `.venv\Scripts\python.exe`)

```powershell
cd C:\Users\User\.gemini\antigravity\scratch\Q-BlockOpt

.\.venv\Scripts\python.exe main.py tune-classical --config config/phase6c.yaml
.\.venv\Scripts\python.exe main.py benchmark-classical --matched-subsets
.\.venv\Scripts\python.exe main.py benchmark-classical --feature-ablation
.\.venv\Scripts\python.exe main.py benchmark-classical --robustness
.\.venv\Scripts\python.exe main.py validate --phase 6c
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

## Key Phase 6B Commands (Windows, `.venv\Scripts\python.exe`)

```powershell
cd C:\Users\User\.gemini\antigravity\scratch\Q-BlockOpt

.\.venv\Scripts\python.exe main.py train-classical --quick
.\.venv\Scripts\python.exe main.py train-classical --config config/phase6.yaml
.\.venv\Scripts\python.exe main.py benchmark-classical --development
.\.venv\Scripts\python.exe main.py validate --phase 6b
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
.\.venv\Scripts\python.exe -m pytest -v --cov=classical_ml --cov-report=term-missing
```

## Key Phase 5 Commands (Windows, `.venv\Scripts\python.exe`)

```powershell
cd C:\Users\User\.gemini\antigravity\scratch\Q-BlockOpt

.\.venv\Scripts\python.exe main.py dataset --phase 5 --quick
.\.venv\Scripts\python.exe main.py dataset --phase 5
.\.venv\Scripts\python.exe main.py analyse --phase 5
.\.venv\Scripts\python.exe main.py validate --phase 5
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
.\.venv\Scripts\python.exe -m pytest -v --cov=data_pipeline --cov-report=term-missing
```

## Key Phase 4 Commands (Windows, `.venv\Scripts\python.exe`)

```powershell
cd C:\Users\User\.gemini\antigravity\scratch\Q-BlockOpt

.\.venv\Scripts\python.exe main.py simulate --group G4 --nodes 20 --topology small_world --transactions 1000
.\.venv\Scripts\python.exe main.py simulate --group G5 --nodes 20 --bandwidth 20 --fanout 3 --transactions 1000
.\.venv\Scripts\python.exe main.py benchmark --phase 4 --pilot
.\.venv\Scripts\python.exe main.py benchmark --phase 4 --quick
.\.venv\Scripts\python.exe main.py benchmark --phase 4 --config config/phase4.yaml
.\.venv\Scripts\python.exe main.py analyse --phase 4
.\.venv\Scripts\python.exe main.py validate --phase 4
.\.venv\Scripts\python.exe main.py compare --groups G1 G2 G3 G2_G3 G4 G5
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
.\.venv\Scripts\python.exe -m pytest -v --cov=network --cov-report=term-missing
```
