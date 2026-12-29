"""Stratified reproducible scenario generator with disjoint split seed families."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from network.config import TopologyType
from network.topology import compute_topology_metrics, generate_topology


@dataclass(frozen=True)
class SimulationScenario:
    """Self-contained reproducible scenario specification with independent seed streams."""

    scenario_id: str
    split: str
    workload_profile: str
    base_arrival_rate_tps: float
    nodes: int
    topology: str
    avg_degree: int
    bandwidth_mbps: float
    base_delay_ms: float
    loss_prob: float
    target_conflict_pct: float
    seed_workload: int
    seed_topology: int
    seed_latency: int
    seed_loss: int
    seed_peer: int
    seed_arrival: int
    is_ood: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_arrival_profile(
    rng: np.random.Generator,
    profile: str,
    base_rate_tps: float,
    times_s: np.ndarray,
    total_duration_s: float,
) -> np.ndarray:
    """Generate realistic time-varying arrival rates (TPS) across the scenario horizon."""
    n = len(times_s)
    frac = times_s / max(1e-6, total_duration_s)
    if profile == "constant":
        rates = np.full(n, base_rate_tps, dtype=float)
    elif profile == "bursty":
        burst = (rng.random(n) < 0.22).astype(float)
        rates = base_rate_tps * (0.65 + 1.85 * burst)
    elif profile == "time_varying":
        rates = base_rate_tps * (0.75 + 0.55 * np.sin(2.0 * np.pi * frac * 2.5))
    elif profile == "sudden_spike":
        spike = ((frac >= 0.35) & (frac < 0.52)).astype(float)
        rates = base_rate_tps * (0.55 + 2.4 * spike)
    elif profile == "gradual_ramp":
        rates = base_rate_tps * (0.25 + 1.55 * frac)
    elif profile == "recovery":
        # High load early, drop mid-way, recover late
        phase = np.where(frac < 0.35, 1.9, np.where(frac < 0.70, 0.35, 0.95))
        rates = base_rate_tps * phase
    else:  # uniform, hotspot, high_conflict
        noise = rng.normal(1.0, 0.12, size=n)
        rates = base_rate_tps * np.clip(noise, 0.3, 2.0)
    return np.maximum(50.0, rates)


def generate_scenarios(cfg: dict[str, Any]) -> list[SimulationScenario]:
    """Generate disjoint pilot/train/val/test/ood_test scenarios via stratified sampling."""
    space = cfg["scenario_space"]
    splits_cfg = cfg["splits"]
    scenarios: list[SimulationScenario] = []

    for split_name, sp_info in splits_cfg.items():
        count = int(sp_info["scenarios"])
        seed_base = int(sp_info["seed_start"])
        rng = np.random.default_rng(seed_base)
        is_ood = split_name == "ood_test"

        workloads = list(space["workloads"])
        rates = list(space["arrival_rates_tps"])
        nodes_list = list(space["nodes"])
        topos = list(space["topologies"])
        bws = list(space["bandwidths_mbps"])
        delays = list(space["delays_ms"])
        losses = list(space["loss_probs"])
        conflicts = list(space["conflict_targets_pct"])

        for i in range(count):
            # Stratified cycling guarantees balanced coverage across regimes!
            if is_ood:
                # Out-of-distribution extremes: high rates, constrained BW, high loss/nodes
                rate = float(rng.choice([10000.0, 15000.0, 18000.0]))
                bw = float(rng.choice([1.0, 2.5, 5.0]))
                delay = float(rng.choice([100.0, 150.0, 200.0]))
                loss = float(rng.choice([0.01, 0.05]))
                nodes = int(rng.choice([50, 100]))
                wl = str(rng.choice(["sudden_spike", "bursty", "high_conflict", "recovery"]))
                topo = str(rng.choice(["ring", "barabasi_albert", "watts_strogatz"]))
                conflict = float(rng.choice([50.0, 75.0, 90.0]))
            else:
                wl = str(workloads[(i + int(rng.integers(0, len(workloads)))) % len(workloads)])
                rate = float(rates[(i * 3 + int(rng.integers(0, 2))) % len(rates)])
                nodes = int(nodes_list[i % len(nodes_list)])
                topo = str(topos[(i + 1) % len(topos)])
                bw = float(bws[(i * 2 + int(rng.integers(0, 2))) % len(bws)])
                delay = float(delays[(i + 2) % len(delays)])
                loss = float(losses[i % len(losses)])
                conflict = float(conflicts[(i * 5) % len(conflicts)])

            # Compute deterministic degree sanity for selected topology
            avg_deg = min(nodes - 1, 2 if topo == "ring" else (nodes - 1 if topo == "full_mesh" else 4))
            sid = f"{split_name}_scn_{i:04d}"
            s_root = seed_base + i * 17
            scenarios.append(
                SimulationScenario(
                    scenario_id=sid,
                    split=split_name,
                    workload_profile=wl,
                    base_arrival_rate_tps=rate,
                    nodes=nodes,
                    topology=topo,
                    avg_degree=max(1, avg_deg),
                    bandwidth_mbps=bw,
                    base_delay_ms=delay,
                    loss_prob=loss,
                    target_conflict_pct=conflict,
                    seed_workload=s_root + 1,
                    seed_topology=s_root + 2,
                    seed_latency=s_root + 3,
                    seed_loss=s_root + 4,
                    seed_peer=s_root + 5,
                    seed_arrival=s_root + 6,
                    is_ood=is_ood,
                )
            )
    return scenarios


def verify_topology_stats(scn: SimulationScenario) -> dict[str, Any]:
    """Build lightweight graph metadata for a scenario (capped at 50 for fast stats)."""
    eff_n = min(scn.nodes, 50)
    g = generate_topology(TopologyType(scn.topology), eff_n, seed=scn.seed_topology, avg_degree=min(eff_n - 1, scn.avg_degree))
    return compute_topology_metrics(g, scn.topology)
