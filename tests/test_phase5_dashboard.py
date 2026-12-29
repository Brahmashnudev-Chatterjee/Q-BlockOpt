"""Smoke test verifying upgraded Phase 5 Streamlit dashboard preserves all phases."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_phase5_dashboard_loads_all_pages() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=20)
    app.run()
    assert not app.exception
    opts = app.sidebar.radio[0].options
    for name in (
        "Overview",
        "Phase 5 ML Dataset Explorer",
        "Action-Outcome Pareto Viewer",
        "Network Communication Lab",
        "Parallel Execution Lab",
        "Layer 2 Rollup Laboratory",
        "Publication Figures",
    ):
        assert name in opts
    # Render both new Phase 5 pages to confirm zero runtime exceptions
    for p5_page in ("Phase 5 ML Dataset Explorer", "Action-Outcome Pareto Viewer"):
        app.sidebar.radio[0].set_value(p5_page).run()
        assert not app.exception
