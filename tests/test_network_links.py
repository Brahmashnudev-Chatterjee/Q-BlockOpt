"""Tests for bandwidth calculation, link transmission duration, and jitter."""

from __future__ import annotations

import numpy as np
import pytest

from network.bandwidth import link_bandwidth_utilisation, transmission_duration_s
from network.link import NetworkLink
from network.network_metrics import (
    communication_overhead_ratio,
    delivery_ratio,
    network_traffic_reduction_pct,
    propagation_latency_improvement_pct,
)


def test_transmission_duration_and_utilisation() -> None:
    # 1,250,000 bytes = 10,000,000 bits -> exactly 1.0s on 10 Mbps link
    assert transmission_duration_s(1_250_000, 10.0) == pytest.approx(1.0)
    assert link_bandwidth_utilisation(1_250_000, 10.0, 2.0) == pytest.approx(0.5)
    assert delivery_ratio(9, 10) == pytest.approx(0.9)
    assert communication_overhead_ratio(200, 100) == pytest.approx(2.0)
    assert network_traffic_reduction_pct(1000, 600) == pytest.approx(40.0)
    assert propagation_latency_improvement_pct(100, 75) == pytest.approx(25.0)

    lnk = NetworkLink(0, 1, bandwidth_mbps=20.0, base_delay_ms=25.0, jitter_ms=3.0)
    rng = np.random.default_rng(42)
    d = lnk.sample_propagation_delay_s(rng)
    assert d >= 0.0005
    assert lnk.transmission_time_s(2500) == pytest.approx(0.001)
