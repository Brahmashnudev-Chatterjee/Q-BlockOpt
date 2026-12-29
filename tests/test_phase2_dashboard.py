"""Smoke tests for upgraded Phase 2 Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_dashboard_loads_all_phase2_nav_pages() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=20)
    app.run()
    assert not app.exception
    assert len(app.title) >= 1
    assert "Q-BlockOpt" in app.title[0].value
    # Verify Phase 2 radio navigation options exist
    nav_options = app.sidebar.radio[0].options
    for expected in (
        "Layer 2 Rollup Laboratory",
        "Batch Explorer",
        "L1 Settlement Explorer",
        "Compression Analytics",
        "G1 vs G2 Comparison",
        "State Consistency",
    ):
        assert expected in nav_options
