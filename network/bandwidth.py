"""Bandwidth modelling and serialization-based transmission-time calculation."""

from __future__ import annotations


def transmission_duration_s(num_bytes: int, bandwidth_mbps: float) -> float:
    """Compute exact transmission time (seconds) from bytes and link bandwidth (Mbps)."""
    if num_bytes < 0:
        raise ValueError(f"num_bytes must be non-negative, got {num_bytes}")
    if bandwidth_mbps <= 0:
        raise ValueError(f"bandwidth_mbps must be positive, got {bandwidth_mbps}")
    bits = float(num_bytes) * 8.0
    bps = float(bandwidth_mbps) * 1_000_000.0
    return bits / bps


def link_bandwidth_utilisation(
    transmitted_bytes: int,
    bandwidth_mbps: float,
    horizon_s: float,
) -> float:
    """Compute link utilisation ratio ``transmitted_bits / (bandwidth_bps * horizon_s)``."""
    if horizon_s <= 0 or bandwidth_mbps <= 0:
        return 0.0
    capacity_bits = float(bandwidth_mbps) * 1_000_000.0 * float(horizon_s)
    return (float(transmitted_bytes) * 8.0) / capacity_bits
