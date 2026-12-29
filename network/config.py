"""Configuration types and synthetic network environment presets for Phase 4."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class NetworkProtocol(str, Enum):
    """Comparable P2P message propagation protocols (N0–N4)."""

    N0 = "N0"  # Reference flooding (with standard deduplication)
    N1 = "N1"  # Fixed-fanout seeded gossip
    N2 = "N2"  # Latency/bandwidth/queue/reliability-aware peer selection
    N3 = "N3"  # Communication-layer message batching & dedup
    N4 = "N4"  # Combined N1+N2+N3 + congestion-aware forwarding


class TopologyType(str, Enum):
    """Supported NetworkX peer-to-peer graph topologies."""

    FULL_MESH = "full_mesh"
    RING = "ring"
    RANDOM = "erdos_renyi"
    SMALL_WORLD = "watts_strogatz"
    SCALE_FREE = "barabasi_albert"


class NetworkEnvironment(str, Enum):
    """Synthetic network environment presets (NOT measured real-world networks)."""

    HIGH_BANDWIDTH = "high_bandwidth"
    MODERATE = "moderate"
    CONSTRAINED = "constrained"
    CONGESTED = "congested"


ENVIRONMENT_PRESETS: dict[NetworkEnvironment, dict[str, float]] = {
    NetworkEnvironment.HIGH_BANDWIDTH: {
        "bandwidth_mbps": 100.0,
        "delay_min_ms": 5.0,
        "delay_max_ms": 20.0,
        "jitter_ms": 2.0,
        "loss_prob": 0.0,
    },
    NetworkEnvironment.MODERATE: {
        "bandwidth_mbps": 20.0,
        "delay_min_ms": 20.0,
        "delay_max_ms": 80.0,
        "jitter_ms": 8.0,
        "loss_prob": 0.001,
    },
    NetworkEnvironment.CONSTRAINED: {
        "bandwidth_mbps": 5.0,
        "delay_min_ms": 50.0,
        "delay_max_ms": 150.0,
        "jitter_ms": 15.0,
        "loss_prob": 0.01,
    },
    NetworkEnvironment.CONGESTED: {
        "bandwidth_mbps": 2.5,
        "delay_min_ms": 40.0,
        "delay_max_ms": 140.0,
        "jitter_ms": 25.0,
        "loss_prob": 0.02,
    },
}


@dataclass(frozen=True)
class NetworkConfig:
    """Validated configuration for discrete-event P2P network simulation."""

    nodes: int = 20
    topology: TopologyType = TopologyType.SMALL_WORLD
    protocol: NetworkProtocol = NetworkProtocol.N0
    environment: NetworkEnvironment = NetworkEnvironment.MODERATE
    bandwidth_mbps: float = 20.0
    delay_min_ms: float = 20.0
    delay_max_ms: float = 80.0
    jitter_ms: float = 8.0
    loss_prob: float = 0.0
    fanout: int = 3
    message_batch_size: int = 25
    message_batch_wait_ms: float = 10.0
    queue_capacity: int = 500
    max_retries: int = 3
    retry_timeout_ms: float = 120.0
    shared_bandwidth: bool = True
    seed: int = 42
    max_sim_time_s: float = 120.0
    max_events: int = 500_000
    avg_degree: int = 4
    er_prob: float = 0.25
    ws_rewire_prob: float = 0.2
    header_bytes: int = 64
    announcement_bytes: int = 96

    def __post_init__(self) -> None:
        if self.nodes < 2:
            raise ValueError(f"nodes must be >= 2, got {self.nodes}")
        if self.bandwidth_mbps <= 0:
            raise ValueError(f"bandwidth_mbps must be > 0, got {self.bandwidth_mbps}")
        if self.delay_min_ms < 0 or self.delay_max_ms < self.delay_min_ms:
            raise ValueError("delay_min_ms must be >= 0 and <= delay_max_ms")
        if not (0.0 <= self.loss_prob <= 1.0):
            raise ValueError(f"loss_prob must be in [0, 1], got {self.loss_prob}")
        if self.fanout < 1:
            raise ValueError(f"fanout must be >= 1, got {self.fanout}")
        if self.message_batch_size < 1:
            raise ValueError(f"message_batch_size must be >= 1, got {self.message_batch_size}")
        if self.queue_capacity < 1:
            raise ValueError(f"queue_capacity must be >= 1, got {self.queue_capacity}")

    @classmethod
    def from_environment(
        cls,
        env: NetworkEnvironment,
        nodes: int = 20,
        topology: TopologyType = TopologyType.SMALL_WORLD,
        protocol: NetworkProtocol = NetworkProtocol.N0,
        seed: int = 42,
        **overrides: object,
    ) -> NetworkConfig:
        preset = dict(ENVIRONMENT_PRESETS[env])
        preset.update(overrides)  # type: ignore[arg-type]
        return cls(
            nodes=nodes,
            topology=topology,
            protocol=protocol,
            environment=env,
            seed=seed,
            **preset,  # type: ignore[arg-type]
        )
