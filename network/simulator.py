"""SimPy discrete-event P2P network simulator supporting protocols N0–N4.

Also emits causal Phase 5 ML observation-window feature logs containing ONLY
current/past metrics (zero future-data leakage, zero artificial labels).
"""

from __future__ import annotations

import time
from typing import Any

import networkx as nx
import numpy as np
import simpy

from network.bandwidth import link_bandwidth_utilisation
from network.config import NetworkConfig, NetworkProtocol
from network.flooding import select_flooding_targets
from network.gossip import select_gossip_targets
from network.link import NetworkLink
from network.message import MessageType, NetworkMessage, compute_payload_digest
from network.peer import NetworkPeer
from network.peer_selection import select_peers_n2
from network.propagation_tracker import PropagationTracker
from network.reliability import FailureSchedule, should_drop_message
from network.topology import compute_topology_metrics, generate_topology


class P2PNetworkSimulator:
    """Discrete-event blockchain overlay network simulator (SIMULATED metrics)."""

    def __init__(
        self,
        config: NetworkConfig,
        graph: nx.Graph | None = None,
        failure_schedule: FailureSchedule | None = None,
    ) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.graph = (
            graph
            if graph is not None
            else generate_topology(
                config.topology,
                config.nodes,
                seed=config.seed,
                avg_degree=config.avg_degree,
                er_prob=config.er_prob,
                ws_rewire_prob=config.ws_rewire_prob,
                ensure_connected=True,
            )
        )
        self.failure_schedule = failure_schedule or FailureSchedule()
        self.env = simpy.Environment()
        self.tracker = PropagationTracker(total_nodes=config.nodes)

        self.peers: dict[int, NetworkPeer] = {}
        self.links: dict[tuple[int, int], NetworkLink] = {}
        self.upload_resources: dict[int, simpy.Resource] = {}
        self.download_resources: dict[int, simpy.Resource] = {}

        for nid in self.graph.nodes():
            self.peers[nid] = NetworkPeer(
                node_id=nid,
                upload_mbps=config.bandwidth_mbps,
                download_mbps=config.bandwidth_mbps,
                queue_capacity=config.queue_capacity,
                peers=sorted(int(p) for p in self.graph.neighbors(nid)),
            )
            self.upload_resources[nid] = simpy.Resource(self.env, capacity=1)
            self.download_resources[nid] = simpy.Resource(self.env, capacity=1)

        for u, v in self.graph.edges():
            base_delay = float(self.rng.uniform(config.delay_min_ms, config.delay_max_ms))
            self.links[(u, v)] = NetworkLink(u, v, config.bandwidth_mbps, base_delay, config.jitter_ms, config.loss_prob)
            self.links[(v, u)] = NetworkLink(v, u, config.bandwidth_mbps, base_delay, config.jitter_ms, config.loss_prob)

        # Counters & traces
        self.messages_generated = 0
        self.messages_transmitted = 0
        self.messages_received = 0
        self.duplicate_messages = 0
        self.lost_messages = 0
        self.retried_messages = 0
        self.failed_deliveries = 0
        self.corrupted_dropped = 0
        self.queue_overflows = 0
        self.total_transmitted_bytes = 0
        self.total_protocol_header_bytes = 0
        self.unique_useful_payload_bytes = 0
        self.message_trace: list[dict[str, Any]] = []
        self.queue_trace: list[dict[str, Any]] = []
        self.feature_windows: list[dict[str, Any]] = []
        self.effective_fanouts: list[int] = []
        self._event_count = 0

        # Message batching buffers per (src, dst) for N3 / N4
        self._batch_buffers: dict[tuple[int, int], list[NetworkMessage]] = {}
        self._batch_timers: set[tuple[int, int]] = set()

    def _choose_targets(self, sender_id: int, incoming_from: int | None) -> list[int]:
        sender = self.peers[sender_id]
        eligible = [p for p in sender.peers if p != incoming_from]
        if not eligible:
            return []
        proto = self.config.protocol
        targets: list[int]
        if proto == NetworkProtocol.N0:
            targets = select_flooding_targets(sender.peers, incoming_from)
        elif proto == NetworkProtocol.N1 or proto == NetworkProtocol.N3:
            targets = select_gossip_targets(eligible, self.config.fanout, self.rng)
        elif proto == NetworkProtocol.N2:
            targets = select_peers_n2(sender, eligible, self.peers, self.config.fanout, self.rng)
        elif proto == NetworkProtocol.N4:
            eff_fanout = self.config.fanout
            if sender.out_queue.occupancy_ratio > 0.65:
                eff_fanout = max(2, eff_fanout - 1)
            targets = select_peers_n2(sender, eligible, self.peers, eff_fanout, self.rng)
        else:
            targets = select_flooding_targets(sender.peers, incoming_from)
        # Verify effective fanout never exceeds eligible peer degree!
        assert len(targets) <= len(eligible)
        self.effective_fanouts.append(len(targets))
        return targets

    def _send_wire(self, msg: NetworkMessage, src: int, dst: int, record_trace: bool) -> Any:
        if self._event_count >= self.config.max_events or self.env.now >= self.config.max_sim_time_s:
            return
        self._event_count += 1
        link = self.links.get((src, dst))
        if link is None:
            self.failed_deliveries += 1
            return

        sender = self.peers[src]
        receiver = self.peers[dst]
        if not sender.out_queue.enqueue(msg, float(self.env.now)):
            self.queue_overflows += 1
            self.failed_deliveries += 1
            return

        # Shared upload/download resource contention
        with self.upload_resources[src].request() as u_req:
            yield u_req
            dequeued = sender.out_queue.dequeue(float(self.env.now))
            if dequeued is None:
                return
            msg, _ = dequeued

            # Check node/link availability at transmission time
            if (
                not self.failure_schedule.is_node_up(src, float(self.env.now))
                or not self.failure_schedule.is_node_up(dst, float(self.env.now))
                or not self.failure_schedule.is_link_up(src, dst, float(self.env.now))
            ):
                self.failed_deliveries += 1
                sender.congestion.record_observation(dst, 0.0, delivered=False)
                return

            tx_dur = link.transmission_time_s(msg.total_bytes)
            yield self.env.timeout(tx_dur)
            msg.transmitted_sim_time_s = float(self.env.now)
            self.messages_transmitted += 1
            self.total_transmitted_bytes += msg.total_bytes
            self.total_protocol_header_bytes += msg.header_size_bytes
            link.transmitted_bytes += msg.total_bytes
            sender.bytes_sent += msg.total_bytes
            sender.messages_sent += 1

        # Propagation + loss + retry loop
        prop_delay = link.sample_propagation_delay_s(self.rng)
        if should_drop_message(self.rng, link.loss_prob):
            self.lost_messages += 1
            link.lost_messages += 1
            sender.congestion.record_observation(dst, prop_delay + tx_dur, delivered=False)
            if msg.retry_count < self.config.max_retries:
                self.retried_messages += 1
                yield self.env.timeout(self.config.retry_timeout_ms / 1000.0)
                retry_msg = msg.clone_for_hop(src, dst, hop_increment=0, retry_count=msg.retry_count + 1)
                self.env.process(self._send_wire(retry_msg, src, dst, record_trace))
            else:
                self.failed_deliveries += 1
            return

        yield self.env.timeout(prop_delay)
        rx_time = float(self.env.now)
        msg.received_sim_time_s = rx_time
        self.messages_received += 1
        receiver.bytes_received += msg.total_bytes
        receiver.messages_received += 1
        sender.congestion.record_observation(dst, prop_delay + tx_dur, delivered=True)

        if not msg.verify_integrity():
            self.corrupted_dropped += 1
            return

        if record_trace and len(self.message_trace) < 5000:
            self.message_trace.append({
                "payload_id": msg.payload_id,
                "src": src, "dst": dst,
                "hop": msg.hop_count, "retry": msg.retry_count,
                "bytes": msg.total_bytes,
                "sim_rx_time_s": round(rx_time, 6),
                "proto": self.config.protocol.value,
            })

        # Deduplicate & forward
        if not receiver.dedup.mark_seen(msg.payload_id):
            self.duplicate_messages += 1
            return

        if not receiver.in_queue.enqueue(msg, rx_time):
            self.queue_overflows += 1
            self.failed_deliveries += 1
            return
        receiver.in_queue.dequeue(rx_time)
        receiver.payloads_delivered.append(msg.payload_id)
        self.tracker.record_delivery(msg.payload_id, dst, rx_time, msg.hop_count)

        # Forward to next eligible neighbours
        targets = self._choose_targets(dst, incoming_from=src)
        for next_dst in targets:
            receiver.forwarding_ops += 1
            fwd = msg.clone_for_hop(dst, next_dst, hop_increment=1)
            self._enqueue_or_send(fwd, dst, next_dst, record_trace)

    def _flush_batch_buffer(self, src: int, dst: int, record_trace: bool) -> None:
        key = (src, dst)
        buf = self._batch_buffers.pop(key, [])
        self._batch_timers.discard(key)
        if not buf:
            return
        if len(buf) == 1:
            self.env.process(self._send_wire(buf[0], src, dst, record_trace))
            return
        # Aggregate header overhead across batched messages (each payload still transmitted intact!)
        total_payload_bytes = sum(m.payload_size_bytes for m in buf)
        # First message drives representative trace; remaining payload IDs propagate cleanly
        for i, m in enumerate(buf):
            eff_header = self.config.header_bytes if i == 0 else 8
            m.header_size_bytes = eff_header
            m.batch_item_count = len(buf)
            self.env.process(self._send_wire(m, src, dst, record_trace))
        _ = total_payload_bytes

    def _batch_timer(self, src: int, dst: int, record_trace: bool) -> Any:
        yield self.env.timeout(self.config.message_batch_wait_ms / 1000.0)
        self._flush_batch_buffer(src, dst, record_trace)

    def _enqueue_or_send(self, msg: NetworkMessage, src: int, dst: int, record_trace: bool) -> None:
        if self.config.protocol in (NetworkProtocol.N3, NetworkProtocol.N4) and self.config.message_batch_size > 1:
            key = (src, dst)
            buf = self._batch_buffers.setdefault(key, [])
            buf.append(msg)
            if len(buf) >= self.config.message_batch_size:
                self._flush_batch_buffer(src, dst, record_trace)
            elif key not in self._batch_timers:
                self._batch_timers.add(key)
                self.env.process(self._batch_timer(src, dst, record_trace))
        else:
            self.env.process(self._send_wire(msg, src, dst, record_trace))

    def broadcast_payload(
        self,
        origin_node: int,
        payload_id: str,
        payload_size_bytes: int,
        message_type: MessageType = MessageType.TX_PAYLOAD,
        schedule_time_s: float = 0.0,
        is_corrupted: bool = False,
        record_trace: bool = False,
    ) -> None:
        """Schedule broadcasting one unique payload from ``origin_node``."""
        def _inject() -> Any:
            if schedule_time_s > self.env.now:
                yield self.env.timeout(schedule_time_s - self.env.now)
            now_s = float(self.env.now)
            self.messages_generated += 1
            self.unique_useful_payload_bytes += payload_size_bytes
            self.tracker.register_origin(payload_id, origin_node, now_s)
            origin = self.peers[origin_node]
            origin.dedup.mark_seen(payload_id)
            root_msg = NetworkMessage(
                message_id=f"m-{self.messages_generated}",
                message_type=message_type,
                origin_node=origin_node,
                sender_node=origin_node,
                destination_node=None,
                payload_id=payload_id,
                payload_hash=compute_payload_digest(payload_id),
                payload_size_bytes=payload_size_bytes,
                header_size_bytes=self.config.header_bytes,
                created_sim_time_s=now_s,
                is_corrupted=is_corrupted,
            )
            for target in self._choose_targets(origin_node, incoming_from=None):
                origin.forwarding_ops += 1
                hop = root_msg.clone_for_hop(origin_node, target, hop_increment=1)
                self._enqueue_or_send(hop, origin_node, target, record_trace)

        self.env.process(_inject())

    def _window_feature_logger(self, window_s: float = 0.1, conflict_ratio: float = 0.0) -> Any:
        """Causal observation-window logger preparing Phase 5 ML features (no labels)."""
        wid = 0
        prev_tx_bytes = 0
        prev_gen = 0
        while self.env.now < self.config.max_sim_time_s:
            t_start = float(self.env.now)
            yield self.env.timeout(window_s)
            t_end = float(self.env.now)
            q_total = sum(p.out_queue.size + p.in_queue.size for p in self.peers.values())
            self.queue_trace.append({"sim_time_s": round(t_end, 4), "total_queue_depth": q_total})
            d_bytes = max(0, self.total_transmitted_bytes - prev_tx_bytes)
            d_gen = max(0, self.messages_generated - prev_gen)
            prev_tx_bytes = self.total_transmitted_bytes
            prev_gen = self.messages_generated
            total_cap_bps = max(1.0, len(self.links) * self.config.bandwidth_mbps * 1e6)
            bw_util = (d_bytes * 8.0) / (total_cap_bps * window_s)
            mean_lat_est = float(np.mean([p.congestion.estimated_latency_s(q) for p in self.peers.values() for q in p.peers])) * 1000.0 if self.links else 0.0
            self.feature_windows.append({
                "window_id": wid,
                "window_start_s": round(t_start, 4),
                "window_end_s": round(t_end, 4),
                # 6 primary planned QML features (causal only — no future leakage!)
                "transaction_arrival_rate": round(d_gen / window_s, 3),
                "mempool_size": q_total,
                "network_latency_ms": round(mean_lat_est, 4),
                "conflict_ratio": round(conflict_ratio, 5),
                "cpu_utilisation": None,  # Populated when coupled to live CPU monitor
                "bandwidth_utilisation": round(bw_util, 6),
                # Auxiliary context features
                "network_queue_depth": q_total,
                "message_loss_count": self.lost_messages,
                "gossip_fanout": self.config.fanout,
            })
            wid += 1
            if q_total == 0 and self.env.now > 0.5 and wid > 2:
                # Avoid idling forever once network drains
                break

    def run(self, log_windows: bool = False, window_s: float = 0.1, conflict_ratio: float = 0.0) -> dict[str, Any]:
        """Run the discrete-event network simulation and return Mode A + Mode B metrics."""
        if log_windows:
            self.env.process(self._window_feature_logger(window_s=window_s, conflict_ratio=conflict_ratio))
        t0 = time.perf_counter_ns()
        self.env.run(until=self.config.max_sim_time_s)
        sim_wall_ms = (time.perf_counter_ns() - t0) / 1e6

        horizon_s = max(1e-6, float(self.env.now))
        prop = self.tracker.summarize()
        topo = compute_topology_metrics(self.graph, self.config.topology.value)
        total_links = max(1, len(self.links))
        avg_bw_util = float(
            np.mean([link_bandwidth_utilisation(lnk.transmitted_bytes, lnk.bandwidth_mbps, horizon_s) for lnk in self.links.values()])
        )
        overhead_ratio = (
            self.total_transmitted_bytes / max(1, self.unique_useful_payload_bytes)
            if self.unique_useful_payload_bytes > 0
            else None
        )
        max_q = max([p.out_queue.max_observed_size for p in self.peers.values()], default=0)
        mean_q_wait_ms = float(np.mean([p.out_queue.mean_wait_s() for p in self.peers.values()])) * 1000.0

        return {
            "benchmark_mode": "simpy_network_simulation",
            "is_simulated": True,
            "protocol": self.config.protocol.value,
            "topology": self.config.topology.value,
            "environment": self.config.environment.value,
            "nodes": self.config.nodes,
            "links": len(self.links),
            "bandwidth_mbps": self.config.bandwidth_mbps,
            "delay_min_ms": self.config.delay_min_ms,
            "delay_max_ms": self.config.delay_max_ms,
            "loss_prob": self.config.loss_prob,
            "fanout": self.config.fanout,
            "requested_fanout": self.config.fanout,
            "mean_effective_fanout": round(float(np.mean(self.effective_fanouts)), 4) if self.effective_fanouts else None,
            "max_effective_fanout": int(max(self.effective_fanouts)) if self.effective_fanouts else None,
            "message_batch_size": self.config.message_batch_size,
            "message_batch_wait_ms": self.config.message_batch_wait_ms,
            "seed": self.config.seed,
            "messages_generated": self.messages_generated,
            "messages_transmitted": self.messages_transmitted,
            "messages_received": self.messages_received,
            "duplicate_messages": self.duplicate_messages,
            "lost_messages": self.lost_messages,
            "retried_messages": self.retried_messages,
            "failed_deliveries": self.failed_deliveries,
            "corrupted_dropped": self.corrupted_dropped,
            "queue_overflows": self.queue_overflows,
            "total_transmitted_bytes": self.total_transmitted_bytes,
            "unique_useful_payload_bytes": self.unique_useful_payload_bytes,
            "protocol_overhead_bytes": self.total_protocol_header_bytes,
            "communication_overhead_ratio": round(overhead_ratio, 4) if overhead_ratio is not None else None,
            "avg_bandwidth_utilisation": round(avg_bw_util, 6),
            "max_queue_size": max_q,
            "mean_queue_wait_ms": round(mean_q_wait_ms, 4),
            "sim_horizon_s": round(horizon_s, 6),
            "simulation_runtime_ms": round(sim_wall_ms, 3),  # Mode A computer runtime!
            **prop,
            **{f"topo_{k}": v for k, v in topo.items() if k not in ("topology", "node_count")},
        }
