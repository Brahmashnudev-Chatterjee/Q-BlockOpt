# Q-BlockOpt

**Quantum Machine Learning-Based Optimisation of Blockchain Transaction Processing Through Adaptive Layer 2 Rollups, Parallel Transaction Execution and Network Communication**

---

## Project Status

- **Phase 0 — Environment Setup:** Completed (`Python 3.11.9` 64-bit, `.venv`).
- **Phase 1 — Group G1 Sequential Baseline:** Completed (v2 corrections & methodology addendum).
- **Phase 2 — Group G2 Layer 2 Rollup-Inspired Batching:** Completed (audited + adversarial test + artifact SHA-256 manifest).
- **Phase 3 — Groups G3 & G2_G3 Dependency-Aware Parallel Execution:** Implemented & verified.
- **Phases 4–7 (Network Opt., Classical ML, QML, Hybrid Controller):** Planned.

## Key Phase 3 Commands (Windows, `.venv\Scripts\python.exe`)

```powershell
cd C:\Users\User\.gemini\antigravity\scratch\Q-BlockOpt

# Single simulations
.\.venv\Scripts\python.exe main.py simulate --group G3 --transactions 1000 --workers 4 --strategy P1 --backend thread
.\.venv\Scripts\python.exe main.py simulate --group G2_G3 --transactions 1000 --workers 4 --batch-size 100

# Benchmarks (pilot, quick, or full)
.\.venv\Scripts\python.exe main.py benchmark --phase 3 --pilot
.\.venv\Scripts\python.exe main.py benchmark --phase 3 --quick
.\.venv\Scripts\python.exe main.py benchmark --phase 3 --config config/phase3.yaml

# Visualisations, validation & comparison
.\.venv\Scripts\python.exe main.py analyse --phase 3
.\.venv\Scripts\python.exe main.py validate --phase 3
.\.venv\Scripts\python.exe main.py compare --groups G1 G2 G3 G2_G3

# Streamlit dashboard & full test suite
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
.\.venv\Scripts\python.exe -m pytest -v --cov=parallel --cov-report=term-missing
```
