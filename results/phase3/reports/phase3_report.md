# Q-BlockOpt — Phase 3 Report: Dependency-Aware Parallel Execution (G3 & G2_G3)

> **Scope:** Single-node multicore simulation (4 physical cores / 4 logical threads, Windows spawn).
> No network optimisation, classical ML, or QML yet. Mode B outputs are **SIMULATED**.

## System Environment & Pilot-Selected Configuration
- **OS:** `Windows-10-10.0.26200-SP0` | **CPU:** `4 cores / 4 threads` | **RAM:** `7.89 GB`
- **Pilot-selected fixed config (seed=99):** `backend=thread`, `workers=4`, `strategy=P1`, `chunk_size=64`, `window_size=500`

## Experiment A — Paired Volume Scaling vs G1 (Matched Capacity = 100)

| Target Group | Volume | Pairs | G1 TPS | Target TPS | Diff % | Speedup | States Equal |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| G2 | 1,000 | 5 | 4598.1 | 3835.3 | -16.46% | 0.835x | True |
| G2 | 5,000 | 5 | 4694.7 | 3921.6 | -16.45% | 0.836x | True |
| G2 | 10,000 | 5 | 4738.0 | 4057.2 | -14.20% | 0.858x | True |
| G2 | 50,000 | 5 | 4766.1 | 3821.5 | -19.91% | 0.801x | True |
| G2 | 100,000 | 5 | 4717.6 | 4054.1 | -13.81% | 0.862x | True |
| G2_G3 | 1,000 | 5 | 4598.1 | 7680.6 | +66.94% | 1.669x | True |
| G2_G3 | 5,000 | 5 | 4694.7 | 7919.1 | +68.81% | 1.688x | True |
| G2_G3 | 10,000 | 5 | 4738.0 | 7947.7 | +68.08% | 1.681x | True |
| G2_G3 | 50,000 | 5 | 4766.1 | 7816.9 | +63.84% | 1.638x | True |
| G2_G3 | 100,000 | 5 | 4717.6 | 8527.9 | +82.62% | 1.826x | True |
| G3 | 1,000 | 5 | 4598.1 | 11756.9 | +157.10% | 2.571x | True |
| G3 | 5,000 | 5 | 4694.7 | 11069.2 | +136.40% | 2.364x | True |
| G3 | 10,000 | 5 | 4738.0 | 12258.7 | +158.85% | 2.588x | True |
| G3 | 50,000 | 5 | 4766.1 | 11956.5 | +151.03% | 2.510x | True |
| G3 | 100,000 | 5 | 4717.6 | 12095.5 | +159.20% | 2.592x | True |

## Experiment B — Worker Scaling & Amdahl Comparison

| Backend | Workers | Oversubscribed | Mean TPS | Speedup S(p) | Efficiency E(p) | Amdahl S_th(p) | Est. f |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| process | 1 | False | 4988.3 | 1.000x | 1.000 | 1.000x | 0.844 |
| process | 2 | False | 5321.7 | 1.067x | 0.533 | 1.730x | 0.844 |
| process | 3 | False | 5188.5 | 1.039x | 0.346 | 2.288x | 0.844 |
| process | 4 | False | 5909.1 | 1.185x | 0.296 | 2.726x | 0.844 |
| process | 8 | True | 4181.7 | 0.838x | 0.105 | 3.828x | 0.844 |
| thread | 1 | False | 5229.0 | 1.000x | 1.000 | 1.000x | 0.843 |
| thread | 2 | False | 8839.4 | 1.700x | 0.850 | 1.729x | 0.843 |
| thread | 3 | False | 10143.2 | 1.949x | 0.650 | 2.284x | 0.843 |
| thread | 4 | False | 10375.0 | 1.905x | 0.476 | 2.721x | 0.843 |
| thread | 8 | True | 8898.8 | 1.697x | 0.212 | 3.815x | 0.843 |

## Experiment C — Parallel Strategy Ablation (P0 / P1 / P2 / P3)

| Profile | Strategy | Mean TPS | Mean Graph (ms) | Mean Sched (ms) |
| :--- | :--- | ---: | ---: | ---: |
| high_conflict | P0 | 5033.1 | 0.0 | 0.0 |
| high_conflict | P1 | 11087.5 | 0.0 | 0.0 |
| high_conflict | P2 | 3792.6 | 181.5604 | 37.1078 |
| high_conflict | P3 | 6392.1 | 177.36780000000002 | 37.4624 |
| hotspot | P0 | 4900.3 | 0.0 | 0.0 |
| hotspot | P1 | 11879.1 | 0.0 | 0.0 |
| hotspot | P2 | 4148.5 | 184.2306 | 31.4392 |
| hotspot | P3 | 7845.2 | 189.53879999999998 | 31.066399999999998 |
| uniform | P0 | 5015.7 | 0.0 | 0.0 |
| uniform | P1 | 10451.5 | 0.0 | 0.0 |
| uniform | P2 | 4040.6 | 180.121 | 31.583800000000004 |
| uniform | P3 | 7655.9 | 125.6674 | 30.289000000000005 |

## Experiment I — Fault Injection Summary

| Fault Case | Passed | Details |
| :--- | :---: | :--- |
| invalid_tx_mix_g3_p3 | True | `committed=400, rejected=100` |
| worker_exception_fallback | True | `fallback=True, reason=RuntimeError: SIMULATED_WORKER_EXCEPTION` |
| stale_state_delta_reexecution | True | `stale=1, reexec=1` |
| randomised_worker_completion_order | True | `roots_equal=True` |
| fee_collector_sender_receiver_barrier | True | `state_match=True` |

## State Consistency Summary
- Exact cross-group state parity verified: `True` (25 checks).
