# Q-BlockOpt — Phase 4 Methodology Addendum & Pre-Phase 5 Audit

**Generated UTC:** `2026-12-29T08:52:27.611681+00:00`  
**Original Phase 3 & Phase 4 results:** Preserved unmodified.  
**Corrected versioned outputs:** Saved in `results/phase3/v2_corrected/` and `results/phase4/v2_corrected/`.

---

## 1. Phase 3 Evidence Recovery (Live Process-Pool & Per-Tx Latency)

- Original Phase 3 `results/phase3/raw/transaction_latency.csv` was 2 bytes (empty after checkpoint resume), and post-shutdown child RSS read `0.0`.
- Executed targeted live-monitored `ProcessPoolExecutor(max_workers=2)` rerun (`n=1,000`, `seed=42`) saved to `results/phase3/v2_corrected/`:
  - `transaction_latency_targeted_v2.csv`: **`1000` real transaction latency rows**.
  - `live_process_pool_resource_sample.json`: `peak_parent_rss_mb=152.54296875`, `peak_child_rss_sum_mb=300.453125`, `max_child_cpu_s=4.171875`, `sample_count=69.0` (sampled **while workers were alive**).

## 2. Exact Canonical Payload Sizing Across G1–G5

- Updated `network/integrated_blockchain.py` so **G3, G2_G3, and G5** compute **exact** serialized canonical byte counts via `serialize_transactions_canonical()` (eliminating the Phase 4 `517 B/tx` estimate!).
- Separated `uncompressed_payload_bytes`, `compressed_payload_bytes`, `commitment_header_bytes`, and `protocol_overhead_bytes` in `results/phase4/v2_corrected/six_group_exact_payload_v2.csv`.

## 3. Degree-Aware Effective Fanout Tracking & Pilot

- `network/simulator.py` now logs `requested_fanout`, `mean_effective_fanout`, and `max_effective_fanout`, asserting `len(targets) <= len(eligible)` on every forwarding step.
- Separate pilot (`seed=99`, `watts_strogatz n=20, avg_degree=4`) compared `fanout=2, 3, 4` (`degree_aware_fanout_pilot.csv`), confirming effective fanout strictly respects node degree.

## 4. Correction of "G5 Universally Best Balanced" Claim via Pareto Analysis

Original Phase 4 prose described G5 as "best balanced." Rigorous **multi-objective Pareto analysis** over `(max local_measured_tps, max delivery_ratio, min mean_propagation_ms, min total_transmitted_bytes)` across exact-payload v2 runs identifies the true **non-dominated Pareto frontier**:

- **Pareto-optimal groups:** **`G2, G2_G3, G3, G5`** (no single group universally dominates all four objectives — `G3` maximizes local TPS, `G2`/`G2_G3` minimize traffic/latency, and `G5` trades modest throughput against lower traffic and latency).
- Full table: `results/phase4/v2_corrected/pareto_six_group_v2.csv`.

## 5. Additional Fault Verification & Measurement Separation

- Verified out-of-order message arrival handling: `passed=True` (`delivery_ratio=1.0`, `payloads=2`).
- Confirmed Mode A (measured local wall-clock TPS/CPU/memory) and Mode B (SimPy **SIMULATED** network latency/traffic/delivery) remain strictly separated in all exports and figures.
