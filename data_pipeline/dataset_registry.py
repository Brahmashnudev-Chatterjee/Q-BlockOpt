"""Versioned dataset registry computing SHA-256 checksums and lineage metadata."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def register_datasets(registry_dir: Path, dataset_files: dict[str, Path], extra_metadata: dict[str, Any] | None = None) -> Path:
    """Write ``dataset_registry.json`` recording exact hashes, sizes, and lineage."""
    registry_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for logical_name, path in dataset_files.items():
        if path.exists():
            entries[logical_name] = {
                "path": str(path),
                "size_bytes": int(path.stat().st_size),
                "sha256": _sha256_file(path),
            }
    payload = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "ml_training_performed": False,
        "datasets": entries,
        "metadata": extra_metadata or {},
    }
    out_path = registry_dir / "dataset_registry.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
