# Q-BlockOpt

**Quantum Machine Learning-Based Optimisation of Blockchain Transaction Processing Through Adaptive Layer 2 Rollups, Parallel Transaction Execution and Network Communication**

---

## Current Status

- **Phase 0 — Environment Setup & Project Initialisation:** Completed (`Python 3.11.9`, 64-bit, `.venv`).
- **Phase 1 — Conventional Sequential Blockchain Baseline (Group G1):** Implemented & ready for review.
- **Phases 2–7 (Rollups, Parallel Execution, Network Opt., Classical ML, QML, Hybrid Controller):** Planned.

> **Scope disclaimer:** Phase 1 implements a single-node account-based sequential blockchain research simulator using **synthetic workloads** and **test-only Ed25519 keys**. It does not implement distributed consensus, finality, or adversarial network security. Mode A reports **measured wall-clock** timings; Mode B reports **simulated** SimPy queue metrics.

---

## Quick Start (Windows, Python 3.11 `.venv`)

```powershell
cd C:\Users\User\.gemini\antigravity\scratch\Q-BlockOpt

# Inspect CLI options
.\.venv\Scripts\python.exe main.py --help

# Run a single sequential G1 simulation
.\.venv\Scripts\python.exe main.py simulate --transactions 1000 --seed 42

# Run rapid development benchmark
.\.venv\Scripts\python.exe main.py benchmark --quick

# Run full Phase 1 benchmark matrix (5 seeds x volumes + profiles + sensitivity + Mode B)
.\.venv\Scripts\python.exe main.py benchmark --config config/phase1.yaml

# Generate all 12 publication figures (PNG 300 DPI + PDF)
.\.venv\Scripts\python.exe main.py analyse --phase 1

# Validate exported Phase 1 artifacts and integrity
.\.venv\Scripts\python.exe main.py validate --phase 1

# Launch interactive Streamlit dashboard
.\.venv\Scripts\python.exe -m streamlit run dashboard.py

# Run automated tests with coverage
.\.venv\Scripts\python.exe -m pytest -v --cov=blockchain --cov=experiments --cov-report=term-missing
```

## Key Phase 1 Modules

| Path | Purpose |
| :--- | :--- |
| `blockchain/account.py` | Account model, Ed25519 test-only key derivation, address validation |
| `blockchain/transaction.py` | Integer-only transactions, canonical SHA-256 hashing, Ed25519 sign/verify |
| `blockchain/state.py` | Atomic account state transitions, replay protection, supply conservation |
| `blockchain/mempool.py` | Deterministic FIFO queue, duplicate/capacity controls, waiting times |
| `blockchain/block.py` | Block headers, domain-separated SHA-256 Merkle tree & inclusion proofs |
| `blockchain/blockchain.py` | Sequential single-node G1 simulator, integrity & replay verification |
| `experiments/workload_generator.py` | Reproducible synthetic workloads (`uniform`, `hotspot`, `high_conflict`, `invalid`) |
| `experiments/benchmark.py` | Mode A wall-clock & Mode B SimPy simulation benchmarks + `psutil` monitoring |
| `experiments/statistical_analysis.py` | Run-level aggregation with Student's *t* 95% confidence intervals |
| `experiments/visualisation.py` | 12 publication-quality charts (PNG 300 DPI + PDF) |
| `config/phase1.yaml` | Configurable Phase 1 experimental matrix |
| `dashboard.py` | Dark navy/cyan/purple Streamlit research dashboard |
| `main.py` | CLI entry point (`simulate`, `benchmark`, `analyse`, `validate`) |
| `requirements.txt` | Pinned dependency lock (includes `cryptography` for Ed25519) |
