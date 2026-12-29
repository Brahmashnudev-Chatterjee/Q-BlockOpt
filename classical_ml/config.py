"""Configuration loader for Phase 6B classical ML experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_phase6_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path if path is not None else PROJECT_ROOT / "config" / "phase6.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
