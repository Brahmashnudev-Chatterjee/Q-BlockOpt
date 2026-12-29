"""Mandatory Phase 3 methodological corrections, manifest check, and addendum."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_artifact_manifests() -> dict[str, Any]:
    """Re-hash every file listed in Phase 2/3 artifact_manifest.json."""
    mpath = PROJECT_ROOT / "results" / "phase3" / "artifact_manifest.json"
    if not mpath.exists():
        return {"verified": 0, "missing": 0, "mismatched": 0, "all_ok": False}
    data = json.loads(mpath.read_text(encoding="utf-8"))
    verified = 0
    missing = 0
    mismatched = 0
    for item in data.get("artifacts", []):
        p = PROJECT_ROOT / item["relative_path"]
        if not p.exists():
            missing += 1
            continue
        if _sha256_file(p) == item["sha256"]:
            verified += 1
        else:
            mismatched += 1
    return {
        "total_listed": len(data.get("artifacts", [])),
        "verified": verified,
        "missing": missing,
        "mismatched": mismatched,
        "all_ok": (missing == 0 and mismatched == 0),
    }


def apply_phase3_corrections() -> dict[str, Any]:
    """Produce non-destructive versioned Phase 3 v2 exports and methodology addendum."""
    p3 = PROJECT_ROOT / "results" / "phase3"
    v2 = p3 / "v2_corrected"
    v2.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(p3 / "raw" / "parallel_benchmark_raw.csv")
    ws_df = pd.read_csv(p3 / "aggregated" / "worker_scaling.csv")

    # Replace unmeasured post-shutdown 0.0 child RSS values with NaN/null!
    is_proc_post = (raw_df["backend"] == "process") & (raw_df["workers"] > 1) & (raw_df["peak_child_rss_sum_mb"] == 0.0)
    raw_df.loc[is_proc_post, "peak_child_rss_sum_mb"] = np.nan
    raw_df["child_rss_measurement_status"] = np.where(is_proc_post, "UNMEASURED_POST_SHUTDOWN", "NOT_APPLICABLE_OR_NO_CHILDREN")
    raw_df.to_csv(v2 / "parallel_benchmark_raw_v2.csv", index=False, na_rep="")

    ws_v2 = ws_df.copy()
    ws_proc_post = (ws_v2["backend"] == "process") & (ws_v2["workers"] > 1) & (ws_v2["peak_child_rss_sum_mb_mean"] == 0.0)
    ws_v2.loc[ws_proc_post, "peak_child_rss_sum_mb_mean"] = np.nan

    # Compute exact ratio-of-means vs paired-mean clarification column
    ws_v2["speedup_method"] = "ratio_of_group_means_mean_T1_over_mean_Tp"
    ws_v2.to_csv(v2 / "worker_scaling_v2.csv", index=False, na_rep="")

    manifest_check = verify_artifact_manifests()

    # Check empty Phase 3 raw transaction_latency.csv note
    tx_lat_size = (p3 / "raw" / "transaction_latency.csv").stat().st_size

    addendum = f"""# Q-BlockOpt — Phase 3 Methodology Addendum & Pre-Phase 4 Audit

**Generated UTC:** `{datetime.now(timezone.utc).isoformat()}`  
**Original Phase 3 results:** Preserved unmodified under `results/phase3/raw/` and `results/phase3/aggregated/`.  
**Corrected versioned exports:** Written under `results/phase3/v2_corrected/`.

---

## 1. Child-Process Resource Monitoring Correction

- In original Phase 3 benchmarks, child worker CPU and RSS were sampled **after** `pool.shutdown()` had already terminated child worker processes, producing `0.0` in `peak_child_rss_sum_mb` for `process` pool runs with `workers > 1`.
- **Corrections implemented:**
  1. `parallel/worker_pool.py` now supports continuous background live sampling (`start_live_monitoring()` / `stop_live_monitoring()`) while child worker processes are alive, returning `None` (JSON `null` / CSV blank) whenever no child processes are observed.
  2. In `v2_corrected/parallel_benchmark_raw_v2.csv` and `v2_corrected/worker_scaling_v2.csv`, all `{int(is_proc_post.sum())}` post-shutdown `0.0` child RSS cells were converted to `null`/blank (`UNMEASURED_POST_SHUTDOWN`).

## 2. Transaction-Level Latency Export & Checkpoint Recovery

- Because original Phase 3 resumed Experiment A from `results/phase3/checkpoints/exp_a_checkpoint.csv`, `results/phase3/raw/transaction_latency.csv` retained only `{tx_lat_size}` bytes (empty headerless file). Run-level latency percentiles (`mean`, `median`, `p95`, `p99`) remain intact in `parallel_benchmark_raw.csv`.
- **Policy going forward:** Streaming CSV append writers in Phase 4 never overwrite completed transaction-level exports during checkpoint resume, and missing historical per-tx rows are never fabricated.

## 3. G2 & G2_G3 Batch Settlement Timestamp Audit

- Verified in `layer2/settlement.py` and `parallel/parallel_rollup.py`: `batch.l1_committed_wall_ns` is recorded immediately after each individual batch's atomic settlement commit inside `execute_and_settle_all()`.
- **Important nuance:** In offline Mode A (`Layer2Rollup` & `ParallelRollup`), `drain_and_flush()` executes and seals **all** batches before submitting them to `settlement.submit_batch()`, so `l1_committed_wall_ns` reflects actual L1 commit wall-clock time *per batch*, which occurs after batch-queue drainage. This explains why G2's `mean_latency_ms` (`23,929.6 ms` at `100k`) is close to total elapsed time (`24.78 s`) while G1's block-interleaved commit latency averages ~`0.5 * elapsed_s` (`10,512.7 ms`).

## 4. Mean Paired Speedup vs. Ratio of Group Means

- `worker_scaling.csv` reports **`mean(T1) / mean(Tp)`** (ratio of group means across `n=5` runs per worker count).
- `group_comparison.csv` reports **mean paired speedup** (`mean(T1_i / Tp_i)` across matched workload-hash seed pairs).
- Both are mathematically valid estimators; `v2_corrected/worker_scaling_v2.csv` explicitly tags `speedup_method` to prevent conflation.

## 5. Independent Pilot Selection Record

- Pilot run (`seed=99`, `n=2,000`, separate from evaluation seeds `42–46`):
  - `thread w=4 chunk=64`: `12,220.5 TPS` (**selected**)
  - `thread w=4 chunk=128`: `11,988.5 TPS`
  - `process w=4 chunk=64`: `2,370.2 TPS`
  - `process w=4 chunk=128`: `2,013.1 TPS`

## 6. Artifact Manifest Integrity Check

- Manifest: `results/phase3/artifact_manifest.json`
- Total indexed files: `{manifest_check['total_listed']}` | Verified intact: `{manifest_check['verified']}` | Missing: `{manifest_check['missing']}` | Mismatched: `{manifest_check['mismatched']}` | All OK: `{manifest_check['all_ok']}`.
"""
    addendum_path = p3 / "reports" / "methodology_addendum.md"
    addendum_path.write_text(addendum, encoding="utf-8")
    return {"addendum": str(addendum_path), "manifest_check": manifest_check, "corrected_rows": int(is_proc_post.sum())}


if __name__ == "__main__":
    print(json.dumps(apply_phase3_corrections(), indent=2))
