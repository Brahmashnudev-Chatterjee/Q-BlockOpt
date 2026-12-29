"""Tests for Phase 4 CLI simulate G4/G5 and network optimizer ranking."""

from __future__ import annotations

import pytest

from main import main as cli_main
from network.network_optimizer import rank_network_configs


def test_network_optimizer_ranking() -> None:
    rows = [
        {"fanout": 2, "mean_propagation_ms": 50.0, "delivery_ratio": 0.70},
        {"fanout": 3, "mean_propagation_ms": 80.0, "delivery_ratio": 0.99},
        {"fanout": 5, "mean_propagation_ms": 70.0, "delivery_ratio": 1.00},
    ]
    ranked = rank_network_configs(rows, metric="mean_propagation_ms", minimize=True, min_delivery_ratio=0.95)
    assert [r["fanout"] for r in ranked] == [5, 3]


def test_cli_simulate_g4_and_g5(capsys: pytest.CaptureFixture[str]) -> None:
    rc4 = cli_main(["simulate", "--group", "G4", "--nodes", "8", "--topology", "small_world", "--transactions", "80", "--accounts", "25"])
    out4 = capsys.readouterr().out
    assert rc4 == 0 and '"integrity_ok": true' in out4

    rc5 = cli_main(["simulate", "--group", "G5", "--nodes", "8", "--bandwidth", "20", "--fanout", "3", "--transactions", "80", "--accounts", "25"])
    out5 = capsys.readouterr().out
    assert rc5 == 0 and '"integrity_ok": true' in out5
