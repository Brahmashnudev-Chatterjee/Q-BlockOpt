"""Discrete-event P2P network communication optimisation package (Groups G4 & G5)."""

from network.bandwidth import link_bandwidth_utilisation, transmission_duration_s
from network.config import ENVIRONMENT_PRESETS, NetworkConfig, NetworkEnvironment, NetworkProtocol, TopologyType
from network.congestion import CongestionMonitor
from network.deduplication import DeduplicationRegistry
from network.flooding import select_flooding_targets
from network.gossip import select_gossip_targets
from network.integrated_blockchain import run_integrated_group
from network.link import NetworkLink
from network.message import MessageType, NetworkMessage, compute_payload_digest
from network.message_queue import BoundedMessageQueue
from network.network_metrics import (
    communication_overhead_ratio,
    delivery_ratio,
    network_traffic_reduction_pct,
    propagation_latency_improvement_pct,
)
from network.network_optimizer import rank_network_configs
from network.peer import NetworkPeer
from network.peer_selection import select_peers_n2
from network.propagation_tracker import PayloadPropagationRecord, PropagationTracker
from network.reliability import FailureSchedule, should_drop_message
from network.simulator import P2PNetworkSimulator
from network.topology import compute_topology_metrics, generate_topology

__all__ = [
    "BoundedMessageQueue",
    "CongestionMonitor",
    "DeduplicationRegistry",
    "ENVIRONMENT_PRESETS",
    "FailureSchedule",
    "MessageType",
    "NetworkConfig",
    "NetworkEnvironment",
    "NetworkLink",
    "NetworkMessage",
    "NetworkPeer",
    "NetworkProtocol",
    "P2PNetworkSimulator",
    "PayloadPropagationRecord",
    "PropagationTracker",
    "TopologyType",
    "communication_overhead_ratio",
    "compute_payload_digest",
    "compute_topology_metrics",
    "delivery_ratio",
    "generate_topology",
    "link_bandwidth_utilisation",
    "network_traffic_reduction_pct",
    "propagation_latency_improvement_pct",
    "rank_network_configs",
    "run_integrated_group",
    "select_flooding_targets",
    "select_gossip_targets",
    "select_peers_n2",
    "should_drop_message",
    "transmission_duration_s",
]
