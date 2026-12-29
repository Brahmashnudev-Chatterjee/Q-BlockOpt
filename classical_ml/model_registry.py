"""Versioned joblib model registry with SHA-256 verification and load timing."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import joblib


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model_artifact(model: object, model_dir: Path, model_name: str) -> dict[str, Any]:
    """Serialize fitted model via joblib and measure file size + load latency."""
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"{model_name}.joblib"
    joblib.dump(model, path)
    size_bytes = int(path.stat().st_size)
    sha = _sha256_file(path)

    t0 = time.perf_counter_ns()
    _ = joblib.load(path)
    load_ms = (time.perf_counter_ns() - t0) / 1e6

    return {
        "model_name": model_name,
        "path": str(path),
        "file_size_bytes": size_bytes,
        "file_size_kb": round(size_bytes / 1024.0, 2),
        "sha256": sha,
        "load_time_ms": round(float(load_ms), 4),
    }


def register_model(
    registry_path: Path,
    entry: dict[str, Any],
) -> None:
    """Append or update a model entry in ``model_registry.json``."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    if registry_path.exists():
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
    else:
        reg = {"schema_version": "1.0", "models": {}}
    entry = dict(entry)
    entry["registered_utc"] = datetime.now(timezone.utc).isoformat()
    reg["models"][entry["model_name"]] = entry
    registry_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def load_registered_model(
    registry_path: Path,
    model_name: str,
    verify_hash: bool = True,
) -> tuple[object, dict[str, Any]]:
    """Load a registered joblib model after verifying its SHA-256 checksum."""
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    if model_name not in reg["models"]:
        raise KeyError(f"Model {model_name!r} not found in registry {registry_path}")
    info = reg["models"][model_name]
    path = Path(info["path"])
    if verify_hash:
        actual = _sha256_file(path)
        if actual != info["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {model_name}: expected {info['sha256']}, got {actual}")
    return joblib.load(path), info
