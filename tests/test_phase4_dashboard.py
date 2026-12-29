"""Smoke test verifying upgraded Phase 4 Streamlit dashboard preserves all phases."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_phase4_dashboard_loads_all_pages() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=20)
    app.run()
    assert not app.exception
    opts = app.sidebar.radio[0].options
    for name in (
        "Network Communication Lab",
        "Network Topology Explorer",
        "Gossip Propagation Visualisation",
        "Network Congestion Monitoring",
        "Bandwidth Analytics",
        "Message Delivery & Reliability",
        "Communication Strategy Comparison",
        "G1–G5 Integrated Comparison",
        "Future ML Feature Monitor",
        "Parallel Execution Lab",
        "Layer 2 Rollup Laboratory",
    ):
        assert name in opts
