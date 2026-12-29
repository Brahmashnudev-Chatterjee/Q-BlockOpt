"""Phase 4 benchmark harness covering Experiments A–J & causal ML feature logging."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import yaml

from blockchain.account import derive_test_keypair
from experiments.benchmark import collect_system_information
from experiments.network_analysis import compute_paired_network_comparison
from experiments.workload_generator import (
    _generate_arrival_times,
    generate_synthetic_workload,
    write_workload_manifest,
)
from network.config import (
    ENVIRONMENT_PRESETS,
    NetworkConfig,
    NetworkEnvironment,
    NetworkProtocol,
    TopologyType,
)
from network.integrated_blockchain import run_integrated_group
from network.message import MessageType
from network.network_optimizer import rank_network_configs
from network.reliability import FailureSchedule
from network.simulator import P2PNetworkSimulator
from network.topology import compute_topology_metrics, generate_topology

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_pilot(cfg: dict[str, Any]) -> tuple[NetworkProtocol, int, int]:
    """Separate pilot run (seed=99) selecting N4 parameters BEFORE evaluation."""
    print("[Pilot] Selecting N4 network parameters on separate pilot seed=99...")
    pilot_rows = []
    p_nodes = int(cfg["experiment"]["pilot_nodes"])
    p_seed = int(cfg["experiment"]["pilot_seed"])
    for fanout in (3, 5):
        for batch_sz in (10, 25):
            ncfg = NetworkConfig.from_environment(
                NetworkEnvironment.MODERATE, nodes=p_nodes,
                topology=TopologyType.SMALL_WORLD, protocol=NetworkProtocol.N4,
                seed=p_seed, fanout=fanout, message_batch_size=batch_sz,
            )
            sim = P2PNetworkSimulator(ncfg)
            for i in range(10):
                sim.broadcast_payload(0, f"pilot-{i}", 10_000, MessageType.BLOCK_PAYLOAD, schedule_time_s=i * 0.02)
            r = sim.run()
            pilot_rows.append(r)
            print(f"  [Pilot] N4 fanout={fanout} batch={batch_sz} -> prop_ms={r['mean_propagation_ms']}, deliv={r['delivery_ratio']:.3f}")
    ranked = rank_network_configs(pilot_rows, metric="mean_propagation_ms", minimize=True, min_delivery_ratio=0.90)
    best = ranked[0] if ranked else pilot_rows[0]
    sel_fanout = int(best["fanout"])
    sel_batch = int(best["message_batch_size"])
    print(f"  [Pilot Selected] protocol=N4, fanout={sel_fanout}, message_batch_size={sel_batch}")
    return NetworkProtocol.N4, sel_fanout, sel_batch


def _run_fault_injection_p4(seed: int = 42) -> list[dict[str, Any]]:
    """Experiment J: Network fault-injection & recovery verification."""
    results: list[dict[str, Any]] = []

    # 1. Duplicate suppression
    cfg1 = NetworkConfig.from_environment(NetworkEnvironment.MODERATE, nodes=10, protocol=NetworkProtocol.N0, seed=seed, loss_prob=0.0)
    s1 = P2PNetworkSimulator(cfg1)
    s1.broadcast_payload(0, "dup-msg-1", 2048, schedule_time_s=0.0)
    s1.broadcast_payload(0, "dup-msg-1", 2048, schedule_time_s=0.01)
    r1 = s1.run()
    results.append({"fault_case": "duplicate_message_suppression", "passed": bool(r1["delivery_ratio"] == 1.0 and r1["payload_count"] == 1), "details": f"payloads={r1['payload_count']}, dups={r1['duplicate_messages']}"})

    # 2. Corrupted payload rejected
    s2 = P2PNetworkSimulator(cfg1)
    s2.broadcast_payload(0, "bad-payload", 2048, is_corrupted=True, schedule_time_s=0.0)
    r2 = s2.run()
    results.append({"fault_case": "corrupted_payload_dropped", "passed": bool(r2["corrupted_dropped"] > 0 and r2["delivery_ratio"] == 0.0), "details": f"corrupted_dropped={r2['corrupted_dropped']}, delivery_ratio={r2['delivery_ratio']}"})

    # 3. Temporary link failure & recovery
    fs = FailureSchedule(down_links={(0, 1): (0.0, 0.25)})
    s3 = P2PNetworkSimulator(cfg1, failure_schedule=fs)
    s3.broadcast_payload(0, "link-fail-1", 1024, schedule_time_s=0.01)
    r3 = s3.run()
    results.append({"fault_case": "temporary_link_failure", "passed": bool(r3["failed_deliveries"] > 0), "details": f"failed={r3['failed_deliveries']}, delivery_ratio={r3['delivery_ratio']:.3f}"})

    # 4. Disconnected peer node
    fs_node = FailureSchedule(down_nodes={1: (0.0, 10.0)})
    s4 = P2PNetworkSimulator(cfg1, failure_schedule=fs_node)
    s4.broadcast_payload(0, "node-down-1", 1024, schedule_time_s=0.0)
    r4 = s4.run()
    results.append({"fault_case": "disconnected_peer_node", "passed": bool(r4["incomplete_payloads"] == 1 and r4["delivery_ratio"] < 1.0), "details": f"incomplete={r4['incomplete_payloads']}, delivery_ratio={r4['delivery_ratio']:.3f}"})

    # 5. Bounded queue overflow detection
    cfg_q = NetworkConfig.from_environment(NetworkEnvironment.CONGESTED, nodes=6, topology=TopologyType.FULL_MESH, protocol=NetworkProtocol.N0, queue_capacity=2, bandwidth_mbps=0.5, seed=seed)
    sq = P2PNetworkSimulator(cfg_q)
    for i in range(25):
        sq.broadcast_payload(0, f"ovf-{i}", 20_000, schedule_time_s=0.0)
    rq = sq.run()
    results.append({"fault_case": "bounded_queue_overflow", "passed": bool(rq["queue_overflows"] > 0), "details": f"overflows={rq['queue_overflows']}, max_q={rq['max_queue_size']}"})

    # 6. High message loss & retransmission exhaustion
    cfg_loss = NetworkConfig.from_environment(NetworkEnvironment.CONSTRAINED, nodes=8, protocol=NetworkProtocol.N0, loss_prob=0.5, max_retries=2, seed=seed)
    sl = P2PNetworkSimulator(cfg_loss)
    sl.broadcast_payload(0, "loss-1", 1024, schedule_time_s=0.0)
    rl = sl.run()
    results.append({"fault_case": "message_loss_and_retries", "passed": bool(rl["lost_messages"] > 0 and rl["retried_messages"] > 0), "details": f"lost={rl['lost_messages']}, retried={rl['retried_messages']}, failed={rl['failed_deliveries']}"})

    # 7. Disconnected graph detection
    g_disc = nx.Graph()
    g_disc.add_nodes_from([0, 1, 2, 3])
    g_disc.add_edges_from([(0, 1), (2, 3)])
    s_disc = P2PNetworkSimulator(NetworkConfig(nodes=4, protocol=NetworkProtocol.N0, seed=seed), graph=g_disc)
    s_disc.broadcast_payload(0, "disc-1", 1024, schedule_time_s=0.0)
    rd = s_disc.run()
    results.append({"fault_case": "disconnected_topology_partial_coverage", "passed": bool(rd["delivery_ratio"] < 0.5 and rd["topo_is_connected"] is False), "details": f"delivery_ratio={rd['delivery_ratio']:.3f}, components={rd['topo_connected_components']}"})

    return results


def _write_phase4_report(
    out_dir: Path,
    sys_info: dict[str, Any],
    pilot_info: dict[str, Any],
    topo_df: pd.DataFrame,
    proto_df: pd.DataFrame,
    six_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    fault_df: pd.DataFrame,
) -> Path:
    path = out_dir / "reports" / "phase4_report.md"
    lines = [
        "# Q-BlockOpt — Phase 4 Report: Network Optimisation & Combined Framework (G4 & G5)",
        "",
        "> **Disclaimer:** All P2P network propagation metrics are **SIMULATED** via SimPy discrete-event",
        "> modelling using synthetic environments. Mode A (local processing TPS/CPU/memory) and Mode B",
        "> (simulated network latency/traffic/delivery) are strictly separated. No distributed consensus,",
        "> Byzantine fault tolerance, or decentralised finality is claimed.",
        "",
        "## System Environment & Pilot-Selected N4 Parameters",
        f"- **OS:** `{sys_info.get('os')}` | **CPU:** `{sys_info.get('physical_cores')} cores` | **Python:** `{sys_info.get('python_version')}` | **Git:** `{sys_info.get('git_commit')}`",
        f"- **Pilot (`seed=99`):** `protocol={pilot_info['protocol']}`, `fanout={pilot_info['fanout']}`, `message_batch_size={pilot_info['message_batch_size']}`",
        "",
        "## Experiment E — Communication Strategy Ablation (SIMULATED, n=20 small-world)",
        "",
        "| Protocol | Mean Prop Lat (ms) | P95 (ms) | Delivery Ratio | Total Bytes | Overhead Ratio | Duplicate Msgs |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for proto, g in proto_df.groupby("protocol", sort=True):
        lines.append(f"| {proto} | {g['mean_propagation_ms'].mean():.2f} | {g['p95_propagation_ms'].mean():.2f} | {g['delivery_ratio'].mean():.4f} | {g['total_transmitted_bytes'].mean():,.0f} | {g['communication_overhead_ratio'].mean():.2f}x | {g['duplicate_messages'].mean():.1f} |")

    lines.extend(["", "## Experiment H — Six-Group Paired Comparison vs G1", "", "| Target | Volume | Pairs | G1 Local TPS | Target Local TPS | Local Diff % | G1 Prop (ms) | Target Prop (ms) | Traffic Red % | State Equal |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"])
    for _, r in paired_df.iterrows():
        lines.append(f"| {r['target_group']} | {int(r['num_transactions']):,} | {int(r['n_pairs'])} | {r['g1_local_tps_mean']:.1f} | {r['target_local_tps_mean']:.1f} | {r['local_tps_improvement_pct_mean']:+.1f}% | {r['g1_prop_latency_ms_mean']:.1f} | {r['target_prop_latency_ms_mean']:.1f} | {r['traffic_reduction_pct_mean']:+.1f}% | {r['all_states_equal']} |")

    lines.extend(["", "## Experiment J — Fault-Injection Results", "", "| Fault Case | Passed | Details |", "| :--- | :---: | :--- |"])
    for _, r in fault_df.iterrows():
        lines.append(f"| {r['fault_case']} | {r['passed']} | `{r['details']}` |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_phase4_benchmark_suite(config_path: Path | None = None, quick: bool = False, pilot_only: bool = False) -> dict[str, Any]:
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "phase4.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    if quick:
        cfg["experiments"]["a_nodes"] = [10, 20]
        cfg["experiments"]["a_seeds"] = [42]
        cfg["experiments"]["b_nodes"] = [5, 10, 20]
        cfg["experiments"]["b_seeds"] = [42, 43]
        cfg["experiments"]["c_nodes"] = [20]
        cfg["experiments"]["c_seeds"] = [42]
        cfg["experiments"]["d_bandwidths_mbps"] = [5.0, 20.0]
        cfg["experiments"]["d_delays_ms"] = [20.0, 100.0]
        cfg["experiments"]["d_seeds"] = [42]
        cfg["experiments"]["e_seeds"] = [42, 43]
        cfg["experiments"]["f_arrival_rates_tps"] = [500.0, 2000.0]
        cfg["experiments"]["f_seeds"] = [42]
        cfg["experiments"]["g_seeds"] = [42]
        cfg["experiments"]["h_volumes"] = [500, 1000]
        cfg["experiments"]["h_seeds"] = [42, 43]
        cfg["experiments"]["i_seeds"] = [42]

    out_dir = PROJECT_ROOT / cfg["paths"]["output_dir"]
    ds_dir = PROJECT_ROOT / cfg["paths"]["dataset_dir"]
    topo_dir = PROJECT_ROOT / cfg["paths"]["topology_dir"]
    ckpt_dir = PROJECT_ROOT / cfg["paths"]["checkpoint_dir"]
    trace_dir = PROJECT_ROOT / cfg["paths"]["trace_dir"]
    for p in (out_dir / "raw", out_dir / "aggregated", out_dir / "figures", out_dir / "logs", out_dir / "reports", topo_dir, ckpt_dir, trace_dir, ds_dir):
        p.mkdir(parents=True, exist_ok=True)

    (out_dir / "experiment_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    sys_info = collect_system_information()
    (out_dir / "system_information.json").write_text(json.dumps(sys_info, indent=2), encoding="utf-8")

    sel_proto, sel_fanout, sel_batch = _run_pilot(cfg)
    if pilot_only:
        return {"protocol": sel_proto.value, "fanout": sel_fanout, "message_batch_size": sel_batch}

    ex = cfg["experiments"]
    df_nodes = int(cfg["defaults"]["nodes"])
    topo_rows, node_rows, fanout_rows, bw_rows, proto_rows, cong_rows, rel_rows, comp_net_rows, six_rows = [], [], [], [], [], [], [], [], []
    msg_traces, q_traces, ml_windows, manifest_entries = [], [], [], []

    # Experiment A — Network topology comparison
    print("\n[Experiment A] Topology Comparison...")
    saved_rep_topo = False
    for topo_s in ex["a_topologies"]:
        topo = TopologyType(topo_s)
        for n in ex["a_nodes"]:
            for seed in ex["a_seeds"]:
                ncfg = NetworkConfig.from_environment(NetworkEnvironment.MODERATE, nodes=int(n), topology=topo, protocol=NetworkProtocol.N0, seed=int(seed))
                sim = P2PNetworkSimulator(ncfg)
                for i in range(10):
                    sim.broadcast_payload(0, f"a-{topo_s}-{n}-{i}", 15_000, MessageType.BLOCK_PAYLOAD, schedule_time_s=i * 0.05)
                r = sim.run()
                topo_rows.append(r)
                if not saved_rep_topo and topo == TopologyType.SMALL_WORLD and int(n) == 20:
                    nx.write_graphml(sim.graph, topo_dir / "representative_small_world_20.graphml")
                    saved_rep_topo = True
    print(f"  [Exp A] {len(topo_rows)} runs complete.")

    # Experiment B — Node scalability (N0 vs N4)
    print("\n[Experiment B] Node Scalability (5–100 nodes, N0 vs N4)...")
    for n in ex["b_nodes"]:
        for proto in (NetworkProtocol.N0, NetworkProtocol.N4):
            for seed in ex["b_seeds"]:
                ncfg = NetworkConfig.from_environment(
                    NetworkEnvironment.MODERATE, nodes=int(n), topology=TopologyType.SMALL_WORLD,
                    protocol=proto, seed=int(seed), fanout=sel_fanout, message_batch_size=sel_batch,
                )
                sim = P2PNetworkSimulator(ncfg)
                for i in range(8):
                    sim.broadcast_payload(0, f"b-{i}", 12_000, MessageType.BLOCK_PAYLOAD, schedule_time_s=i * 0.05)
                node_rows.append(sim.run())
    print(f"  [Exp B] {len(node_rows)} runs complete.")

    # Experiment C — Gossip fanout sensitivity
    print("\n[Experiment C] Gossip Fanout Sensitivity...")
    for n in ex["c_nodes"]:
        for f in ex["c_fanouts"]:
            for seed in ex["c_seeds"]:
                ncfg = NetworkConfig.from_environment(NetworkEnvironment.MODERATE, nodes=int(n), topology=TopologyType.SMALL_WORLD, protocol=NetworkProtocol.N1, seed=int(seed), fanout=int(f))
                sim = P2PNetworkSimulator(ncfg)
                for i in range(10):
                    sim.broadcast_payload(0, f"c-{i}", 12_000, MessageType.BLOCK_PAYLOAD, schedule_time_s=i * 0.05)
                fanout_rows.append(sim.run())
    print(f"  [Exp C] {len(fanout_rows)} runs complete.")

    # Experiment D — Bandwidth & delay sensitivity (reduced factorial)
    print("\n[Experiment D] Bandwidth & Delay Sensitivity...")
    for bw in ex["d_bandwidths_mbps"]:
        for delay in (10.0, 50.0, 100.0):
            for seed in ex["d_seeds"]:
                ncfg = NetworkConfig(nodes=df_nodes, topology=TopologyType.SMALL_WORLD, protocol=NetworkProtocol.N4, bandwidth_mbps=float(bw), delay_min_ms=float(delay), delay_max_ms=float(delay), jitter_ms=2.0, fanout=sel_fanout, message_batch_size=sel_batch, seed=int(seed))
                sim = P2PNetworkSimulator(ncfg)
                for i in range(10):
                    sim.broadcast_payload(0, f"d-{i}", 20_000, MessageType.BLOCK_PAYLOAD, schedule_time_s=i * 0.05)
                bw_rows.append(sim.run())
    print(f"  [Exp D] {len(bw_rows)} runs complete.")

    # Experiment E — Communication strategy ablation (N0–N4)
    print("\n[Experiment E] Communication Strategy Ablation (N0–N4)...")
    for proto_s in ex["e_protocols"]:
        proto = NetworkProtocol(proto_s)
        for seed in ex["e_seeds"]:
            ncfg = NetworkConfig.from_environment(NetworkEnvironment.MODERATE, nodes=df_nodes, topology=TopologyType.SMALL_WORLD, protocol=proto, seed=int(seed), fanout=sel_fanout, message_batch_size=sel_batch)
            sim = P2PNetworkSimulator(ncfg)
            for i in range(12):
                sim.broadcast_payload(0, f"e-{i}", 20_000, MessageType.BLOCK_PAYLOAD, schedule_time_s=i * 0.04, record_trace=(int(seed) == 42 and proto in (NetworkProtocol.N0, NetworkProtocol.N4)))
            r = sim.run(log_windows=(int(seed) == 42 and proto == NetworkProtocol.N4))
            proto_rows.append(r)
            if int(seed) == 42 and sim.message_trace:
                msg_traces.extend(sim.message_trace)
            if int(seed) == 42 and proto == NetworkProtocol.N4:
                q_traces.extend(sim.queue_trace)
                ml_windows.extend(sim.feature_windows)
    print(f"  [Exp E] {len(proto_rows)} runs complete.")

    # Experiment F — Network congestion
    print("\n[Experiment F] Network Congestion (Constant & Bursty)...")
    for pat in ex["f_patterns"]:
        for rate in ex["f_arrival_rates_tps"]:
            for seed in ex["f_seeds"]:
                rng = np.random.default_rng(int(seed))
                arrs = _generate_arrival_times(rng, 25, float(rate) / 100.0, pat)  # Block arrival rate = tx_rate / 100
                ncfg = NetworkConfig.from_environment(NetworkEnvironment.CONGESTED, nodes=15, protocol=NetworkProtocol.N4, seed=int(seed), fanout=sel_fanout, message_batch_size=sel_batch, queue_capacity=100)
                sim = P2PNetworkSimulator(ncfg)
                for i, at in enumerate(arrs):
                    sim.broadcast_payload(0, f"f-{i}", 25_000, MessageType.BLOCK_PAYLOAD, schedule_time_s=float(at))
                r = sim.run()
                r["arrival_pattern"] = pat
                r["tx_arrival_rate_tps"] = float(rate)
                cong_rows.append(r)
    print(f"  [Exp F] {len(cong_rows)} runs complete.")

    # Experiment G — Reliability sensitivity
    print("\n[Experiment G] Reliability & Loss Sensitivity...")
    for loss in ex["g_loss_probs"]:
        for seed in ex["g_seeds"]:
            ncfg = NetworkConfig.from_environment(NetworkEnvironment.MODERATE, nodes=df_nodes, protocol=NetworkProtocol.N4, loss_prob=float(loss), seed=int(seed), fanout=sel_fanout, message_batch_size=sel_batch)
            sim = P2PNetworkSimulator(ncfg)
            for i in range(10):
                sim.broadcast_payload(0, f"g-{i}", 12_000, MessageType.BLOCK_PAYLOAD, schedule_time_s=i * 0.05)
            rel_rows.append(sim.run())
    print(f"  [Exp G] {len(rel_rows)} runs complete.")

    # Experiment H — Integrated Six-Group Comparison (G1, G2, G3, G2_G3, G4, G5)
    print("\n[Experiment H] Six-Group Integrated Comparison (G1–G5)...")
    num_accounts = int(cfg["defaults"]["num_accounts"])
    kp_cache: dict[int, list[Any]] = {}
    def get_kps(s: int) -> list[Any]:
        if s not in kp_cache:
            kp_cache[s] = [derive_test_keypair(seed=s, index=i) for i in range(num_accounts)]
        return kp_cache[s]

    for vol in ex["h_volumes"]:
        for seed in ex["h_seeds"]:
            wl = generate_synthetic_workload(int(vol), seed=int(seed), profile="uniform", num_accounts=num_accounts, keypair_cache=get_kps(int(seed)))
            manifest_entries.append(wl.metadata)
            for grp in ("G1", "G2", "G3", "G2_G3", "G4", "G5"):
                proto = NetworkProtocol.N4 if grp in ("G4", "G5") else NetworkProtocol.N0
                ncfg = NetworkConfig.from_environment(NetworkEnvironment.MODERATE, nodes=df_nodes, topology=TopologyType.SMALL_WORLD, protocol=proto, seed=int(seed), fanout=sel_fanout, message_batch_size=sel_batch)
                row = run_integrated_group(grp, wl, ncfg, capacity=100, compression_level=6, max_propagated_units=int(cfg["defaults"]["max_propagated_units"]), log_ml_windows=(grp == "G5" and int(seed) == 42 and int(vol) == 1000))
                if row.get("ml_feature_windows"):
                    ml_windows.extend(row["ml_feature_windows"])
                row.pop("ml_feature_windows", None)
                six_rows.append(row)
        print(f"  [Exp H] volume={int(vol):,} complete.")

    # Experiment I — L2 compression & network bandwidth interaction
    print("\n[Experiment I] Compression x Bandwidth Interaction...")
    for env_s in ex["i_environments"]:
        env_e = NetworkEnvironment(env_s)
        for lvl in ex["i_compression_levels"]:
            # Approximate payload sizes from real Phase 2 Exp D compression ratios!
            size_factor = {0: 1.0, 1: 0.447, 6: 0.421, 9: 0.418}.get(int(lvl), 1.0)
            unit_bytes = int(round(51748 * size_factor))
            for seed in ex["i_seeds"]:
                ncfg = NetworkConfig.from_environment(env_e, nodes=df_nodes, protocol=NetworkProtocol.N4, seed=int(seed), fanout=sel_fanout, message_batch_size=sel_batch)
                sim = P2PNetworkSimulator(ncfg)
                for i in range(10):
                    sim.broadcast_payload(0, f"i-{lvl}-{i}", unit_bytes, MessageType.BATCH_PAYLOAD, schedule_time_s=i * 0.05)
                r = sim.run()
                r["compression_level"] = int(lvl)
                r["compression_label"] = "none" if lvl == 0 else f"zlib-{lvl}"
                r["unit_payload_bytes"] = unit_bytes
                comp_net_rows.append(r)
    print(f"  [Exp I] {len(comp_net_rows)} runs complete.")

    # Experiment J — Fault injection
    print("\n[Experiment J] Network Fault Injection...")
    fault_rows = _run_fault_injection_p4(seed=42)
    for fr in fault_rows:
        print(f"  [Fault] {fr['fault_case']}: PASS={fr['passed']} ({fr['details']})")

    # Export ALL required Phase 4 artifacts
    topo_df = pd.DataFrame(topo_rows)
    node_df = pd.DataFrame(node_rows)
    fan_df = pd.DataFrame(fanout_rows)
    bw_df = pd.DataFrame(bw_rows)
    proto_df = pd.DataFrame(proto_rows)
    cong_df = pd.DataFrame(cong_rows)
    rel_df = pd.DataFrame(rel_rows)
    comp_net_df = pd.DataFrame(comp_net_rows)
    six_df = pd.DataFrame(six_rows)
    fault_df = pd.DataFrame(fault_rows)
    paired_df = compute_paired_network_comparison(six_df)

    all_raw = pd.concat([six_df, proto_df.assign(group="NET_ABL")], ignore_index=True)
    all_raw.to_csv(out_dir / "raw" / "network_benchmark_raw.csv", index=False, na_rep="")
    proto_df.groupby("protocol", as_index=False)[["mean_propagation_ms", "p95_propagation_ms", "delivery_ratio", "total_transmitted_bytes", "communication_overhead_ratio", "duplicate_messages"]].mean().to_csv(out_dir / "aggregated" / "network_benchmark_summary.csv", index=False, na_rep="")
    topo_df.to_csv(out_dir / "raw" / "topology_comparison.csv", index=False, na_rep="")
    node_df.to_csv(out_dir / "raw" / "node_scalability.csv", index=False, na_rep="")
    fan_df.to_csv(out_dir / "raw" / "gossip_fanout_sensitivity.csv", index=False, na_rep="")
    bw_df.to_csv(out_dir / "raw" / "bandwidth_sensitivity.csv", index=False, na_rep="")
    proto_df.to_csv(out_dir / "raw" / "communication_strategy_ablation.csv", index=False, na_rep="")
    cong_df.to_csv(out_dir / "raw" / "congestion_metrics.csv", index=False, na_rep="")
    rel_df.to_csv(out_dir / "raw" / "reliability_metrics.csv", index=False, na_rep="")
    proto_df[["protocol", "seed", "mean_propagation_ms", "median_propagation_ms", "p95_propagation_ms", "p99_propagation_ms", "time_to_50_ms", "time_to_90_ms", "time_to_95_ms", "time_to_100_ms", "delivery_ratio"]].to_csv(out_dir / "raw" / "propagation_metrics.csv", index=False, na_rep="")
    pd.DataFrame(msg_traces).to_csv(trace_dir / "network_message_trace.csv", index=False, na_rep="")
    pd.DataFrame(q_traces).to_csv(trace_dir / "network_queue_trace.csv", index=False, na_rep="")
    pd.DataFrame(ml_windows).to_csv(ds_dir / "ml_observation_windows.csv", index=False, na_rep="")
    all_raw[["protocol", "nodes", "bandwidth_mbps", "avg_bandwidth_utilisation", "total_transmitted_bytes"]].to_csv(out_dir / "raw" / "bandwidth_utilisation.csv", index=False, na_rep="")
    six_df.to_csv(out_dir / "aggregated" / "six_group_comparison.csv", index=False, na_rep="")
    paired_df.to_csv(out_dir / "aggregated" / "paired_comparison.csv", index=False, na_rep="")
    comp_net_df.to_csv(out_dir / "raw" / "compression_network_interaction.csv", index=False, na_rep="")
    six_df[["num_transactions", "seed", "group", "state_root", "integrity_ok", "supply_conserved"]].to_csv(out_dir / "aggregated" / "state_consistency.csv", index=False, na_rep="")
    fault_df.to_csv(out_dir / "aggregated" / "fault_injection_results.csv", index=False, na_rep="")
    six_df[["group", "num_transactions", "seed", "local_measured_tps", "local_elapsed_s", "simulation_runtime_ms"]].to_csv(out_dir / "raw" / "resource_usage.csv", index=False, na_rep="")

    manifest_path = write_workload_manifest(manifest_entries, ds_dir)
    pilot_info = {"protocol": sel_proto.value, "fanout": sel_fanout, "message_batch_size": sel_batch}
    report_path = _write_phase4_report(out_dir, sys_info, pilot_info, topo_df, proto_df, six_df, paired_df, fault_df)

    all_eq = bool(paired_df["all_states_equal"].all()) if not paired_df.empty else True
    all_fault = bool(fault_df["passed"].all()) if not fault_df.empty else True
    res_json = {
        "schema_version": "1.0",
        "experiment_name": cfg["experiment"]["name"],
        "quick_mode": quick,
        "pilot_selected": pilot_info,
        "system_information": sys_info,
        "all_states_equal": all_eq,
        "all_fault_checks_passed": all_fault,
        "ml_feature_window_count": len(ml_windows),
        "paired_comparison": json.loads(paired_df.to_json(orient="records")),
        "fault_injection_results": fault_rows,
        "workload_manifest_path": str(manifest_path.relative_to(PROJECT_ROOT)),
        "report_path": str(report_path.relative_to(PROJECT_ROOT)),
    }
    (out_dir / "aggregated" / "phase4_results.json").write_text(json.dumps(res_json, indent=2), encoding="utf-8")
    print(f"\nPhase 4 benchmark complete. Outputs saved to {out_dir}")
    return res_json
