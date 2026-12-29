# Q-BlockOpt

**Quantum Machine Learning-Based Optimisation of Blockchain Transaction Processing Through Adaptive Layer 2 Rollups, Parallel Transaction Execution and Network Communication**

---

## Project Status

- **Phase 0 — Environment Setup:** Completed (`Python 3.11.9` 64-bit, `.venv`).
- **Phase 1 — Group G1 Sequential Baseline:** Completed (original evidence preserved; versioned v2 corrections in `results/phase1/v2_corrected/` and `results/phase1/reports/methodology_addendum.md`).
- **Phase 2 — Group G2 Layer 2 Rollup-Inspired Batching:** Implemented & verified.
- **Phases 3–7 (Parallel Execution, Network Opt., Classical ML, QML, Hybrid Controller):** Planned.

> **Disclaimer:** G1 and G2 are single-node research simulators using **synthetic workloads** and **test-only Ed25519 keys**. G2 is a rollup-inspired simulation (no fraud proofs, validity proofs, decentralised sequencer, or decentralised DA). Mode B outputs are **SIMULATED** queue metrics.

---

## Quick Start (Windows, Python 3.11 `.venv`)

```powershell
cd C:\Users\User\.gemini\antigravity\scratch\Q-BlockOpt

# Single simulations
.\.venv\Scripts\python.exe main.py simulate --group G1 --transactions 1000 --block-capacity 100 --seed 42
.\.venv\Scripts\python.exe main.py simulate --group G2 --transactions 1000 --batch-size 100 --seed 42

# Phase 2 paired benchmarks (quick or full)
.\.venv\Scripts\python.exe main.py benchmark --phase 2 --quick
.\.venv\Scripts\python.exe main.py benchmark --phase 2 --config config/phase2.yaml

# Generate Phase 2 figures (16 charts x PNG 300 DPI + PDF)
.\.venv\Scripts\python.exe main.py analyse --phase 2

# Validate Phase 2 outputs & display paired comparison table
.\.venv\Scripts\python.exe main.py validate --phase 2
.\.venv\Scripts\python.exe main.py compare --groups G1 G2

# Launch interactive Streamlit dashboard
.\.venv\Scripts\python.exe -m streamlit run dashboard.py

# Run complete test suite with coverage
.\.venv\Scripts\python.exe -m pytest -v --cov=blockchain --cov=layer2 --cov-report=term-missing
```
*(Note: for G1 CLI simulation, pass `--block-capacity 100` or `--batch-size 100`.)*
