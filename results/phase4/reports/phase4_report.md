# Q-BlockOpt — Phase 4 Report: Network Optimisation & Combined Framework (G4 & G5)

> **Disclaimer:** All P2P network propagation metrics are **SIMULATED** via SimPy discrete-event
> modelling using synthetic environments. Mode A (local processing TPS/CPU/memory) and Mode B
> (simulated network latency/traffic/delivery) are strictly separated. No distributed consensus,
> Byzantine fault tolerance, or decentralised finality is claimed.

## System Environment & Pilot-Selected N4 Parameters
- **OS:** `Windows-10-10.0.26200-SP0` | **CPU:** `4 cores` | **Python:** `3.11.9` | **Git:** `3aaf05e4d878fb9fdeec5c79928f3abcb5958d6d`
- **Pilot (`seed=99`):** `protocol=N4`, `fanout=5`, `message_batch_size=10`

## Experiment E — Communication Strategy Ablation (SIMULATED, n=20 small-world)

| Protocol | Mean Prop Lat (ms) | P95 (ms) | Delivery Ratio | Total Bytes | Overhead Ratio | Duplicate Msgs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| N0 | 154.76 | 238.43 | 1.0000 | 14,690,861 | 61.21x | 504.0 |
| N1 | 154.76 | 238.43 | 1.0000 | 14,690,861 | 61.21x | 504.0 |
| N2 | 154.76 | 238.43 | 1.0000 | 14,690,861 | 61.21x | 504.0 |
| N3 | 179.83 | 278.04 | 1.0000 | 14,690,099 | 61.21x | 504.0 |
| N4 | 179.83 | 278.04 | 1.0000 | 14,690,099 | 61.21x | 504.0 |

## Experiment H — Six-Group Paired Comparison vs G1

| Target | Volume | Pairs | G1 Local TPS | Target Local TPS | Local Diff % | G1 Prop (ms) | Target Prop (ms) | Traffic Red % | State Equal |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| G2 | 1,000 | 5 | 4838.5 | 3878.2 | -20.1% | 523.5 | 215.1 | +56.6% | True |
| G2 | 5,000 | 5 | 5085.5 | 4175.1 | -17.9% | 583.9 | 157.6 | +56.5% | True |
| G2 | 10,000 | 5 | 5018.7 | 4204.3 | -16.2% | 238.9 | 158.3 | +56.5% | True |
| G2 | 50,000 | 5 | 4696.8 | 4062.1 | -13.1% | 221.8 | 158.7 | +56.5% | True |
| G2 | 100,000 | 5 | 4684.2 | 4005.7 | -13.6% | 221.8 | 158.7 | +56.4% | True |
| G3 | 1,000 | 5 | 4838.5 | 11382.6 | +133.8% | 523.5 | 573.5 | +0.1% | True |
| G3 | 5,000 | 5 | 5085.5 | 12862.9 | +152.9% | 583.9 | 865.7 | +0.1% | True |
| G3 | 10,000 | 5 | 5018.7 | 12733.5 | +153.8% | 238.9 | 677.3 | +0.1% | True |
| G3 | 50,000 | 5 | 4696.8 | 10647.2 | +129.3% | 221.8 | 220.6 | +0.3% | True |
| G3 | 100,000 | 5 | 4684.2 | 11383.7 | +147.4% | 221.8 | 221.2 | +0.4% | True |
| G2_G3 | 1,000 | 5 | 4838.5 | 8391.6 | +73.9% | 523.5 | 276.0 | +57.4% | True |
| G2_G3 | 5,000 | 5 | 5085.5 | 8024.1 | +57.8% | 583.9 | 234.1 | +57.2% | True |
| G2_G3 | 10,000 | 5 | 5018.7 | 8458.7 | +68.6% | 238.9 | 158.2 | +57.2% | True |
| G2_G3 | 50,000 | 5 | 4696.8 | 7513.4 | +61.1% | 221.8 | 157.5 | +57.3% | True |
| G2_G3 | 100,000 | 5 | 4684.2 | 8231.5 | +78.2% | 221.8 | 157.6 | +57.3% | True |
| G4 | 1,000 | 5 | 4838.5 | 4972.4 | +3.0% | 523.5 | 550.0 | +0.0% | True |
| G4 | 5,000 | 5 | 5085.5 | 5030.1 | -1.1% | 583.9 | 603.0 | +0.0% | True |
| G4 | 10,000 | 5 | 5018.7 | 5008.9 | -0.2% | 238.9 | 257.5 | +0.0% | True |
| G4 | 50,000 | 5 | 4696.8 | 4542.8 | -2.8% | 221.8 | 245.7 | +0.0% | True |
| G4 | 100,000 | 5 | 4684.2 | 4651.8 | +1.2% | 221.8 | 245.7 | +0.0% | True |
| G5 | 1,000 | 5 | 4838.5 | 8522.4 | +76.8% | 523.5 | 299.7 | +57.4% | True |
| G5 | 5,000 | 5 | 5085.5 | 8581.6 | +68.7% | 583.9 | 268.2 | +57.2% | True |
| G5 | 10,000 | 5 | 5018.7 | 8438.6 | +68.2% | 238.9 | 181.1 | +57.2% | True |
| G5 | 50,000 | 5 | 4696.8 | 7875.9 | +68.5% | 221.8 | 181.1 | +57.3% | True |
| G5 | 100,000 | 5 | 4684.2 | 7955.1 | +72.4% | 221.8 | 181.2 | +57.3% | True |

## Experiment J — Fault-Injection Results

| Fault Case | Passed | Details |
| :--- | :---: | :--- |
| duplicate_message_suppression | True | `payloads=1, dups=26` |
| corrupted_payload_dropped | True | `corrupted_dropped=4, delivery_ratio=0.0` |
| temporary_link_failure | True | `failed=2, delivery_ratio=1.000` |
| disconnected_peer_node | True | `incomplete=1, delivery_ratio=0.889` |
| bounded_queue_overflow | True | `overflows=129, max_q=2` |
| message_loss_and_retries | True | `lost=24, retried=20, failed=4` |
| disconnected_topology_partial_coverage | True | `delivery_ratio=0.333, components=2` |
