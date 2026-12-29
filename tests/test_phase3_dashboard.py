"""Smoke test verifying upgraded Phase 3 Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_phase3_dashboard_loads_cleanly() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=20)
    app.run()
    assert not app.exception
    opts = app.sidebar.radio[0].options
    for name in (
        "Parallel Execution Lab",
        "Dependency Graph Explorer",
        "Worker Monitoring",
        "Amdahl Scaling Analysis",
        "G1/G2/G3/G2_G3 Comparison",
    ):
        assert name in opts
