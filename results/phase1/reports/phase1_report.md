# Q-BlockOpt — Phase 1 Baseline Benchmark Report (Group G1)

> **Scope:** Single-node conventional sequential account-based blockchain simulator.
> No distributed consensus, finality, Layer 2 rollups, parallel workers, or ML models.
> All workloads are **synthetic**; Mode B outputs are **simulated** queue metrics.

## System Environment

- **OS:** `Windows-10-10.0.26200-SP0`
- **CPU:** `Intel64 Family 6 Model 60 Stepping 3, GenuineIntel` (4 cores / 4 logical threads)
- **RAM:** `7.89 GB`
- **Python:** `3.11.9`
- **Git commit:** `6c727659526ecce2bcb0a01bff52899795842b8c` (dirty=True)

## Main Volume Scaling Results (Mode A — Offline Wall-Clock, Uniform, Block Capacity = 100)

| Volume | Runs | Mean TPS | 95% CI (TPS) | Mean Elapsed (s) | Mean Latency (ms) | P95 (ms) | P99 (ms) | Peak Mem (MB) | Integrity | Supply Conserved |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 1,000 | 5 | 5032.09 | [4790.1, 5274.1] | 0.1990 | 22.326 | 40.947 | 40.956 | 144.2 | True | True |
| 5,000 | 5 | 4684.59 | [4353.0, 5016.2] | 1.0702 | 123.870 | 212.636 | 221.056 | 157.6 | True | True |
| 10,000 | 5 | 5000.44 | [4779.4, 5221.4] | 2.0019 | 212.425 | 391.461 | 406.337 | 172.4 | True | True |
| 50,000 | 5 | 4999.78 | [4859.1, 5140.4] | 10.0046 | 1037.150 | 1950.861 | 2035.856 | 260.4 | True | True |
| 100,000 | 5 | 4800.71 | [4767.0, 4834.4] | 20.8308 | 2061.175 | 3863.598 | 4038.769 | 370.4 | True | True |

## Workload Profile Comparison (Mode A — Offline Wall-Clock)

| Profile | Volume | Runs | Mean TPS | Mean Latency (ms) | P99 (ms) | CPU Util (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| high_conflict | 10,000 | 5 | 4799.55 | 218.642 | 428.252 | 95.3 |
| hotspot | 10,000 | 5 | 4873.21 | 209.881 | 404.188 | 96.9 |
| uniform | 10,000 | 5 | 5000.44 | 212.425 | 406.337 | 97.6 |

## Block Capacity Sensitivity (Mode A — Offline Wall-Clock)

| Block Capacity | Volume | Runs | Mean TPS | Mean Latency (ms) | P99 (ms) | Total Blocks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 10,000 | 5 | 4559.59 | 0.000 | 0.000 | 200 |
| 100 | 10,000 | 5 | 4557.47 | 0.000 | 0.000 | 100 |
| 250 | 10,000 | 5 | 4992.55 | 0.000 | 0.000 | 40 |
| 500 | 10,000 | 5 | 5238.85 | 0.000 | 0.000 | 20 |

## Invalid Transaction Workload Verification

- Submitted: `1000`
- Committed: `800`
- Rejected: `200` (20.00%)
- Integrity OK: `True`
- Supply Conserved: `True`

## Mode B — Arrival-Driven Discrete-Event Simulation (SimPy — SIMULATED Metrics)

| Pattern | Arrival Rate (TPS) | Calibrated Service (us) | Simulated TPS | Mean Sim Latency (ms) | P99 Sim Latency (ms) | Max Queue |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| constant | 500.0 | 199.98 | 500.05 | 0.200 | 0.200 | 0 |
| constant | 2000.0 | 199.98 | 2000.12 | 0.200 | 0.200 | 0 |
| constant | 5000.0 | 199.98 | 5000.00 | 0.200 | 0.200 | 0 |
| bursty | 500.0 | 199.98 | 501.76 | 0.200 | 0.200 | 0 |
| bursty | 2000.0 | 199.98 | 2006.98 | 0.226 | 0.400 | 3 |
| bursty | 5000.0 | 199.98 | 4999.54 | 6.138 | 12.130 | 64 |
