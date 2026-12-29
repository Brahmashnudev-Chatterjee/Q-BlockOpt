# Q-BlockOpt — Phase 2 Report: Layer 2 Rollup-Inspired Batching (G1 vs G2)

> **Scope:** Single-sequencer rollup-inspired simulator with stdlib `zlib` compression,
> local data availability emulation, and simulated Layer 1 commitment-only settlement.
> **NOT** a production optimistic or ZK rollup (no fraud/validity proofs or decentralised DA).

## System Environment
- **OS:** `Windows-10-10.0.26200-SP0`
- **CPU:** `Intel64 Family 6 Model 60 Stepping 3, GenuineIntel` (4 cores / 4 threads)
- **Python:** `3.11.9` | **Git:** `ecf69ec554b4112cc923ed31f180f5da0d8a728f`

## Paired G1 vs G2 Results (Matched Instrumentation, Interleaved Order)

| Suite | Profile | Volume | Cap | Pairs | G1 TPS | G2 TPS | Diff % | Speedup | Settle Ops Red % | Data Red % | State Equal |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| exp_a_volume_scaling | uniform | 1,000 | 100 | 5 | 4994.9 | 4220.9 | -15.38% | 0.846x | 0.0% | 56.7% | True |
| exp_a_volume_scaling | uniform | 5,000 | 100 | 5 | 5037.8 | 4266.8 | -15.28% | 0.847x | 0.0% | 56.6% | True |
| exp_a_volume_scaling | uniform | 10,000 | 100 | 5 | 4758.2 | 3977.4 | -16.29% | 0.837x | 0.0% | 56.5% | True |
| exp_a_volume_scaling | uniform | 50,000 | 100 | 5 | 4654.9 | 3782.9 | -18.54% | 0.815x | 0.0% | 56.5% | True |
| exp_a_volume_scaling | uniform | 100,000 | 100 | 5 | 4960.8 | 4076.8 | -17.75% | 0.822x | 0.0% | 56.5% | True |
| exp_b_capacity_sensitivity | uniform | 10,000 | 50 | 5 | 4867.6 | 4040.1 | -16.98% | 0.830x | 0.0% | 54.5% | True |
| exp_b_capacity_sensitivity | uniform | 10,000 | 100 | 5 | 4912.5 | 4181.8 | -14.76% | 0.852x | 0.0% | 56.5% | True |
| exp_b_capacity_sensitivity | uniform | 10,000 | 250 | 5 | 5025.1 | 4018.1 | -20.05% | 0.800x | 0.0% | 58.1% | True |
| exp_b_capacity_sensitivity | uniform | 10,000 | 500 | 5 | 4586.3 | 3924.9 | -14.10% | 0.859x | 0.0% | 58.7% | True |
| exp_b_capacity_sensitivity | uniform | 10,000 | 1000 | 5 | 5113.7 | 4131.1 | -19.10% | 0.809x | 0.0% | 59.0% | True |
| exp_c_workload_sensitivity | high_conflict | 10,000 | 100 | 5 | 4286.8 | 3798.1 | -10.28% | 0.897x | 0.0% | 70.7% | True |
| exp_c_workload_sensitivity | hotspot | 10,000 | 100 | 5 | 4473.7 | 3960.2 | -11.19% | 0.888x | 0.0% | 57.3% | True |
| exp_c_workload_sensitivity | uniform | 10,000 | 100 | 5 | 4018.5 | 3344.5 | -15.00% | 0.850x | 0.0% | 56.5% | True |

## Experiment D — Compression Sensitivity (G2)

| Algorithm | Runs | Original Bytes | Compressed Bytes | Ratio | Reduction % | Comp Time (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 5 | 5174750 | 5174750 | 1.000x | 0.00% | 0.064 |
| zlib-1 | 5 | 5174750 | 2313023 | 2.237x | 55.30% | 80.503 |
| zlib-6 | 5 | 5174750 | 2178669 | 2.375x | 57.90% | 148.818 |
| zlib-9 | 5 | 5174750 | 2162826 | 2.393x | 58.20% | 197.511 |

## Experiment F — Integrity & Fault Injection

| Fault Case | Passed | Details |
| :--- | :---: | :--- |
| invalid_transactions | True | `committed=800, rejected=200, audit=OK` |
| duplicate_batch_submission | True | `reason=DUPLICATE_BATCH_SUBMISSION` |
| corrupted_batch_payload | True | `reason=CORRUPTED_COMPRESSED_PAYLOAD` |
| missing_batch_payload | True | `reason=MISSING_PAYLOAD` |
| incorrect_state_commitment | True | `reason=BATCH_COMMITMENT_MISMATCH` |
| interrupted_settlement | True | `reason=SETTLEMENT_INTERRUPTED, rollback_ok=True, retry_ok=True` |
| invalid_batch_sequence | True | `reason=INVALID_BATCH_SEQUENCE_EXPECTED_0_GOT_1` |

## State Consistency Verification
- Total paired comparisons checked: `65`
- Exact G1==G2 state equality: `True`

## Experiment E — Mode B SimPy Arrival Simulation (SIMULATED Metrics Only)

Total simulated scenarios executed: `135`.
