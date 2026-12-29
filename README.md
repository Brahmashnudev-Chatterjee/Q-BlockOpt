# Q-BlockOpt

**Quantum Machine Learning-Based Optimisation of Blockchain Transaction Processing Through Adaptive Layer 2 Rollups, Parallel Transaction Execution and Network Communication**

---

## Project Status

- **Phase 0:** Environment setup (`Python 3.11.9` 64-bit, `.venv`).
- **Phase 1 (G1):** Sequential blockchain baseline (v2 corrected).
- **Phase 2 (G2):** Layer 2 rollup-inspired batching & lossless `zlib` compression (audited + adversarial test).
- **Phase 3 (G3 / G2_G3):** Dependency-aware parallel execution (v2 corrected + manifest check).
- **Phase 4 (G4 / G5):** Discrete-event P2P network communication optimisation (`N0–N4`), integrated 6-group comparison (`G1–G5`), and causal ML observation-window feature logging (v2 corrected with exact payload sizing and Pareto frontier analysis).
- **Phase 5 (Datasets):** Stratified reproducible ML dataset generation (Dataset A congestion prediction & Dataset B configuration action-outcome), causal feature engineering, train-only quantile labelling, anti-leakage audit, classical & 6-qubit quantum angle preprocessing, SHA-256 dataset registry. **No ML/QML models trained yet.**
- **Phases 6–7:** Classical ML baselines, 6-qubit VQC & QSVM, adaptive controller (*Planned*).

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
