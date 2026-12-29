"""Configuration loader for Phase 5 ML dataset generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_phase5_configs(config_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    if config_dir is None:
        config_dir = PROJECT_ROOT / "config"
    return {
        "phase5": load_yaml(config_dir / "phase5.yaml"),
        "schema": load_yaml(config_dir / "feature_schema.yaml"),
        "labels": load_yaml(config_dir / "congestion_labels.yaml"),
        "actions": load_yaml(config_dir / "action_space.yaml"),
    }
