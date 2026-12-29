"""Phase 1 benchmark harness for the conventional sequential blockchain (G1).

Implements two clearly separated benchmark modes:
- Mode A (``offline_wall_clock``): Pre-generates and Ed25519-signs all
  transactions outside the measured interval, then measures sequential mempool
  submission, validation, execution, and block commitment using
  ``time.perf_counter_ns()``.
- Mode B (``simpy_arrival_simulation``): Deterministic SimPy discrete-event
  queue simulation driven by arrival schedules and a service time calibrated
  from Mode A measurements. Simulated throughput is explicitly labelled as
  SIMULATED and never conflated with measured hardware throughput.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import psutil
import simpy
import yaml

from blockchain.blockchain import Blockchain
from experiments.statistical_analysis import aggregate_benchmark_dataframe
from experiments.workload_generator import (
    GeneratedWorkload,
    generate_synthetic_workload,
    save_workload_jsonl,
    write_workload_manifest,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ProcessResourceMonitor:
    """Background psutil sampler recording process CPU % and RSS memory."""

    def __init__(self, sample_interval_s: float = 0.05) -> None:
        self.sample_interval_s = sample_interval_s
        self._proc = psutil.Process(os.getpid())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, float]] = []
        self._cpu_start: float = 0.0
        self._t_start_ns: int = 0
        self._t_end_ns: int = 0
        self._cpu_end: float = 0.0

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                mem_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)
                cpu_pct = self._proc.cpu_percent(interval=None)
                self.samples.append(
                    {
                        "elapsed_s": (time.perf_counter_ns() - self._t_start_ns) / 1e9,
                        "rss_mb": mem_mb,
                        "cpu_pct": cpu_pct,
                    }
                )
            except psutil.Error:
                break
            self._stop_event.wait(self.sample_interval_s)

    def start(self) -> None:
        """Start monitoring current process resource usage."""
        self.samples.clear()
        self._proc.cpu_percent(interval=None)  # Prime baseline counter
        cpu_times = self._proc.cpu_times()
        self._cpu_start = float(cpu_times.user + cpu_times.system)
        self._t_start_ns = time.perf_counter_ns()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, float]:
        """Stop monitoring and return summary CPU and peak RSS metrics."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._t_end_ns = time.perf_counter_ns()
        cpu_times = self._proc.cpu_times()
        self._cpu_end = float(cpu_times.user + cpu_times.system)
        mem_now_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)

        elapsed_s = max(1e-9, (self._t_end_ns - self._t_start_ns) / 1e9)
        cpu_time_s = max(0.0, self._cpu_end - self._cpu_start)
        cpu_util_pct = (cpu_time_s / elapsed_s) * 100.0
        peak_rss_mb = max([mem_now_mb] + [s["rss_mb"] for s in self.samples])
        mean_rss_mb = (
            float(np.mean([s["rss_mb"] for s in self.samples]))
            if self.samples
            else mem_now_mb
        )
        return {
            "cpu_time_s": round(cpu_time_s, 6),
            "cpu_utilisation_pct": round(cpu_util_pct, 3),
            "peak_memory_mb": round(peak_rss_mb, 3),
            "mean_memory_mb": round(mean_rss_mb, 3),
            "sample_count": float(len(self.samples)),
        }


def collect_system_information() -> dict[str, Any]:
    """Record hardware, OS, Python, package, and Git metadata for reproducibility."""
    git_commit = "unknown"
    git_dirty = None
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True
        ).strip()
        git_dirty = len(status_out) > 0
    except Exception:
        pass

    mem = psutil.virtual_memory()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_threads": psutil.cpu_count(logical=True),
        "total_ram_gb": round(mem.total / (1024.0**3), 2),
        "available_ram_gb": round(mem.available / (1024.0**3), 2),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "psutil_monitoring_note": (
            "Process-level RSS and CPU times measured via psutil background "
            "sampling thread; cpu_utilisation_pct = (delta_cpu_time / elapsed_wall_s) * 100 "
            "(single-core saturation ~ 100%)."
        ),
    }


def _clone_fresh_transactions(transactions: list[Any]) -> list[Any]:
    """Create fresh Transaction instances resetting lifecycle/timing fields."""
    from blockchain.transaction import Transaction, TransactionStatus

    return [
        Transaction(
            tx_id=tx.tx_id,
            sender=tx.sender,
            receiver=tx.receiver,
            amount=tx.amount,
            fee=tx.fee,
            nonce=tx.nonce,
            arrival_sim_time=tx.arrival_sim_time,
            public_key_hex=tx.public_key_hex,
            signature=tx.signature,
            status=TransactionStatus.PENDING,
            validation_result="UNVALIDATED",
        )
        for tx in transactions
    ]


def run_offline_benchmark(
    workload: GeneratedWorkload,
    block_capacity: int = 100,
    mempool_capacity: int = 200_000,
    experiment_suite: str = "main_volume_scaling",
    sample_interval_s: float = 0.05,
    record_per_tx_details: bool = True,
    verify_integrity: bool = True,
    verify_state_replay: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute one Mode A offline wall-clock sequential benchmark run.

    Returns
    -------
    tuple
        ``(summary_row, tx_latency_rows, block_rows, rejection_rows, resource_rows)``
    """
    fresh_txs = _clone_fresh_transactions(workload.transactions)
    chain = Blockchain(
        initial_state=workload.initial_state,
        block_capacity=block_capacity,
        mempool_capacity=mempool_capacity,
        record_per_tx_details=record_per_tx_details,
    )

    monitor = ProcessResourceMonitor(sample_interval_s=sample_interval_s)
    monitor.start()

    t_start_ns = time.perf_counter_ns()
    chain.submit_transactions(fresh_txs)
    proc_summary = chain.process_mempool(flush_final=True)
    t_end_ns = time.perf_counter_ns()

    res_metrics = monitor.stop()
    elapsed_ns = max(1, t_end_ns - t_start_ns)
    elapsed_s = elapsed_ns / 1e9

    integrity_ok, integrity_reason = (
        chain.verify_chain_integrity(verify_state_replay=verify_state_replay)
        if verify_integrity
        else (True, "SKIPPED")
    )
    supply_conserved = chain.state.verify_supply_conservation()
    final_state_root = chain.state.compute_state_root()

    latencies_ns = chain.finalize_tx_latencies_ns()
    latencies_ms = np.asarray(latencies_ns, dtype=float) / 1e6 if latencies_ns else np.array([0.0])

    committed = int(chain.committed_count)
    submitted = int(chain.submitted_count)
    rejected = int(chain.rejected_count)
    tps = committed / elapsed_s if elapsed_s > 0 else 0.0

    denom_tx = max(1, committed)
    denom_proc = max(1, proc_summary["processed"])
    denom_blocks = max(1, len(chain.block_records))

    run_id = f"{experiment_suite}_{workload.workload_id}_bc{block_capacity}"
    summary_row: dict[str, Any] = {
        "run_id": run_id,
        "experiment_suite": experiment_suite,
        "benchmark_mode": "offline_wall_clock",
        "group": "G1",
        "workload_id": workload.workload_id,
        "workload_profile": workload.profile,
        "seed": workload.seed,
        "arrival_pattern": workload.arrival_pattern,
        "arrival_rate_tps": workload.arrival_rate_tps,
        "num_transactions": workload.num_transactions,
        "num_accounts": workload.num_accounts,
        "block_capacity": block_capacity,
        "mempool_capacity": mempool_capacity,
        "dataset_hash": workload.dataset_hash,
        "generation_time_ms": round(workload.generation_time_ns / 1e6, 3),
        "submitted_tx": submitted,
        "valid_tx": int(chain.valid_count),
        "rejected_tx": rejected,
        "committed_tx": committed,
        "total_blocks": len(chain.block_records),
        "elapsed_s": round(elapsed_s, 6),
        "tps": round(tps, 3),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 6),
        "median_latency_ms": round(float(np.median(latencies_ms)), 6),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 6),
        "p99_latency_ms": round(float(np.percentile(latencies_ms, 99)), 6),
        "max_latency_ms": round(float(np.max(latencies_ms)), 6),
        "mean_mempool_wait_ms": round((chain.total_mempool_wait_ns / denom_proc) / 1e6, 6),
        "max_mempool_size": int(chain.mempool.max_observed_size),
        "total_submit_ms": round(chain.total_submit_ns / 1e6, 3),
        "total_sig_verify_ms": round(chain.total_sig_verify_ns / 1e6, 3),
        "total_validation_ms": round(chain.total_validation_ns / 1e6, 3),
        "total_execution_ms": round(chain.total_execution_ns / 1e6, 3),
        "total_block_create_ms": round(chain.total_block_create_ns / 1e6, 3),
        "total_block_commit_ms": round(chain.total_block_commit_ns / 1e6, 3),
        "mean_sig_verify_us": round((chain.total_sig_verify_ns / denom_proc) / 1e3, 3),
        "mean_validation_us": round((chain.total_validation_ns / denom_proc) / 1e3, 3),
        "mean_execution_us": round((chain.total_execution_ns / denom_tx) / 1e3, 3),
        "mean_block_create_us": round((chain.total_block_create_ns / denom_blocks) / 1e3, 3),
        "success_rate_pct": round((committed / max(1, submitted)) * 100.0, 4),
        "rejection_rate_pct": round((rejected / max(1, submitted)) * 100.0, 4),
        "cpu_time_s": res_metrics["cpu_time_s"],
        "cpu_utilisation_pct": res_metrics["cpu_utilisation_pct"],
        "peak_memory_mb": res_metrics["peak_memory_mb"],
        "mean_memory_mb": res_metrics["mean_memory_mb"],
        "integrity_ok": bool(integrity_ok),
        "integrity_reason": integrity_reason,
        "supply_conserved": bool(supply_conserved),
        "total_supply": int(chain.state.total_supply()),
        "initial_total_supply": int(chain.state.initial_total_supply),
        "final_state_root": final_state_root,
    }

    tx_rows: list[dict[str, Any]] = []
    if record_per_tx_details:
        for rec in chain.tx_records:
            arrival = rec.get("arrival_wall_ns")
            commit = rec.get("commit_ns")
            lat_ms = (max(0, int(commit) - int(arrival)) / 1e6) if (arrival is not None and commit is not None) else 0.0
            tx_rows.append(
                {
                    "run_id": run_id,
                    "experiment_suite": experiment_suite,
                    "workload_profile": workload.profile,
                    "num_transactions": workload.num_transactions,
                    "block_capacity": block_capacity,
                    "seed": workload.seed,
                    "tx_id": rec["tx_id"],
                    "block_index": rec["block_index"],
                    "arrival_sim_time": rec["arrival_sim_time"],
                    "latency_ms": round(lat_ms, 6),
                    "mempool_wait_ms": round(rec["mempool_wait_ns"] / 1e6, 6),
                    "sig_verify_us": round(rec["sig_verify_ns"] / 1e3, 3),
                    "validation_us": round(rec["validation_ns"] / 1e3, 3),
                    "execution_us": round(rec["execution_ns"] / 1e3, 3),
                }
            )

    block_rows = [
        {
            "run_id": run_id,
            "experiment_suite": experiment_suite,
            "workload_profile": workload.profile,
            "num_transactions": workload.num_transactions,
            "block_capacity": block_capacity,
            "seed": workload.seed,
            **br,
        }
        for br in chain.block_records
    ]

    rejection_rows = [
        {
            "run_id": run_id,
            "experiment_suite": experiment_suite,
            "workload_profile": workload.profile,
            "num_transactions": workload.num_transactions,
            "seed": workload.seed,
            **rj,
        }
        for rj in chain.rejected_records
    ]

    resource_rows = [
        {
            "run_id": run_id,
            "experiment_suite": experiment_suite,
            "workload_profile": workload.profile,
            "num_transactions": workload.num_transactions,
            "block_capacity": block_capacity,
            "seed": workload.seed,
            **s,
        }
        for s in monitor.samples
    ]

    return summary_row, tx_rows, block_rows, rejection_rows, resource_rows


def run_mode_b_simpy_simulation(
    arrival_times: list[float],
    calibrated_service_time_s: float,
    block_capacity: int = 100,
    arrival_pattern: str = "constant",
    arrival_rate_tps: float = 2000.0,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run deterministic Mode B SimPy discrete-event queue simulation.

    Service time is calibrated from Mode A mean per-transaction processing
    time (``elapsed_s / committed_tx``). Results represent SIMULATED queue
    dynamics, NOT measured hardware throughput.
    """
    env = simpy.Environment()
    server = simpy.Resource(env, capacity=1)
    queue_trace: list[dict[str, Any]] = []
    latencies_s: list[float] = []
    waits_s: list[float] = []
    pending_in_block = 0
    block_count = 0

    def tx_proc(arr_t: float) -> Any:
        nonlocal pending_in_block, block_count
        yield env.timeout(max(0.0, arr_t - env.now))
        enqueue_t = float(env.now)
        queue_trace.append(
            {
                "sim_time_s": round(enqueue_t, 6),
                "queue_length": len(server.queue) + len(server.users),
                "event": "arrive",
            }
        )
        with server.request() as req:
            yield req
            start_t = float(env.now)
            waits_s.append(start_t - enqueue_t)
            yield env.timeout(calibrated_service_time_s)
            end_t = float(env.now)
            pending_in_block += 1
            if pending_in_block >= block_capacity:
                block_count += 1
                pending_in_block = 0
            latencies_s.append(end_t - enqueue_t)
            queue_trace.append(
                {
                    "sim_time_s": round(end_t, 6),
                    "queue_length": len(server.queue),
                    "event": "complete",
                }
            )

    for arr_t in arrival_times:
        env.process(tx_proc(float(arr_t)))
    env.run()

    if pending_in_block > 0:
        block_count += 1

    total_sim_s = max(1e-9, float(env.now))
    n_tx = len(arrival_times)
    lat_ms = np.asarray(latencies_s, dtype=float) * 1000.0
    wait_ms = np.asarray(waits_s, dtype=float) * 1000.0
    max_q = max([int(r["queue_length"]) for r in queue_trace], default=0)

    summary = {
        "benchmark_mode": "simpy_arrival_simulation",
        "is_simulated": True,
        "group": "G1",
        "arrival_pattern": arrival_pattern,
        "arrival_rate_tps": arrival_rate_tps,
        "calibrated_service_time_us": round(calibrated_service_time_s * 1e6, 3),
        "num_transactions": n_tx,
        "block_capacity": block_capacity,
        "seed": seed,
        "total_sim_time_s": round(total_sim_s, 6),
        "simulated_tps": round(n_tx / total_sim_s, 3),
        "mean_sim_latency_ms": round(float(np.mean(lat_ms)), 6),
        "p95_sim_latency_ms": round(float(np.percentile(lat_ms, 95)), 6),
        "p99_sim_latency_ms": round(float(np.percentile(lat_ms, 99)), 6),
        "mean_sim_wait_ms": round(float(np.mean(wait_ms)), 6),
        "max_queue_length": max_q,
        "simulated_blocks": block_count,
    }
    return summary, queue_trace


def _write_phase1_report(
    output_dir: Path,
    system_info: dict[str, Any],
    summary_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    mode_b_summaries: list[dict[str, Any]],
    invalid_summary: dict[str, Any] | None,
) -> Path:
    """Write an auto-generated Markdown report grounded exclusively in real measurements."""
    report_path = output_dir / "reports" / "phase1_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    main_df = summary_df[summary_df["experiment_suite"] == "main_volume_scaling"]
    lines = [
        "# Q-BlockOpt — Phase 1 Baseline Benchmark Report (Group G1)",
        "",
        "> **Scope:** Single-node conventional sequential account-based blockchain simulator.",
        "> No distributed consensus, finality, Layer 2 rollups, parallel workers, or ML models.",
        "> All workloads are **synthetic**; Mode B outputs are **simulated** queue metrics.",
        "",
        "## System Environment",
        "",
        f"- **OS:** `{system_info.get('os')}`",
        f"- **CPU:** `{system_info.get('processor')}` ({system_info.get('physical_cores')} cores / {system_info.get('logical_threads')} logical threads)",
        f"- **RAM:** `{system_info.get('total_ram_gb')} GB`",
        f"- **Python:** `{system_info.get('python_version')}`",
        f"- **Git commit:** `{system_info.get('git_commit')}` (dirty={system_info.get('git_dirty')})",
        "",
        "## Main Volume Scaling Results (Mode A — Offline Wall-Clock, Uniform, Block Capacity = 100)",
        "",
        "| Volume | Runs | Mean TPS | 95% CI (TPS) | Mean Elapsed (s) | Mean Latency (ms) | P95 (ms) | P99 (ms) | Peak Mem (MB) | Integrity | Supply Conserved |",
        "| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]

    for _, row in main_df.sort_values("num_transactions").iterrows():
        ci_str = (
            f"[{row['tps_ci95_low']:.1f}, {row['tps_ci95_high']:.1f}]"
            if pd.notna(row.get("tps_ci95_low"))
            else "N/A (n=1)"
        )
        lines.append(
            f"| {int(row['num_transactions']):,} | {int(row['n_runs'])} | "
            f"{row['tps_mean']:.2f} | {ci_str} | {row['elapsed_s_mean']:.4f} | "
            f"{row['mean_latency_ms_mean']:.3f} | {row['p95_latency_ms_mean']:.3f} | "
            f"{row['p99_latency_ms_mean']:.3f} | {row['peak_memory_mb_mean']:.1f} | "
            f"{row.get('all_integrity_ok')} | {row.get('all_supply_conserved')} |"
        )

    prof_df = summary_df[summary_df["experiment_suite"] == "workload_profile_comparison"]
    if not prof_df.empty:
        lines.extend(
            [
                "",
                "## Workload Profile Comparison (Mode A — Offline Wall-Clock)",
                "",
                "| Profile | Volume | Runs | Mean TPS | Mean Latency (ms) | P99 (ms) | CPU Util (%) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, row in prof_df.iterrows():
            lines.append(
                f"| {row['workload_profile']} | {int(row['num_transactions']):,} | {int(row['n_runs'])} | "
                f"{row['tps_mean']:.2f} | {row['mean_latency_ms_mean']:.3f} | "
                f"{row['p99_latency_ms_mean']:.3f} | {row['cpu_utilisation_pct_mean']:.1f} |"
            )

    bc_df = summary_df[summary_df["experiment_suite"] == "block_capacity_sensitivity"]
    if not bc_df.empty:
        lines.extend(
            [
                "",
                "## Block Capacity Sensitivity (Mode A — Offline Wall-Clock)",
                "",
                "| Block Capacity | Volume | Runs | Mean TPS | Mean Latency (ms) | P99 (ms) | Total Blocks |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, row in bc_df.sort_values("block_capacity").iterrows():
            avg_blocks = int(
                raw_df[
                    (raw_df["experiment_suite"] == "block_capacity_sensitivity")
                    & (raw_df["block_capacity"] == row["block_capacity"])
                ]["total_blocks"].mean()
            )
            lines.append(
                f"| {int(row['block_capacity'])} | {int(row['num_transactions']):,} | {int(row['n_runs'])} | "
                f"{row['tps_mean']:.2f} | {row['mean_latency_ms_mean']:.3f} | "
                f"{row['p99_latency_ms_mean']:.3f} | {avg_blocks} |"
            )

    if invalid_summary is not None:
        lines.extend(
            [
                "",
                "## Invalid Transaction Workload Verification",
                "",
                f"- Submitted: `{invalid_summary['submitted_tx']}`",
                f"- Committed: `{invalid_summary['committed_tx']}`",
                f"- Rejected: `{invalid_summary['rejected_tx']}` ({invalid_summary['rejection_rate_pct']:.2f}%)",
                f"- Integrity OK: `{invalid_summary['integrity_ok']}`",
                f"- Supply Conserved: `{invalid_summary['supply_conserved']}`",
            ]
        )

    if mode_b_summaries:
        lines.extend(
            [
                "",
                "## Mode B — Arrival-Driven Discrete-Event Simulation (SimPy — SIMULATED Metrics)",
                "",
                "| Pattern | Arrival Rate (TPS) | Calibrated Service (us) | Simulated TPS | Mean Sim Latency (ms) | P99 Sim Latency (ms) | Max Queue |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in mode_b_summaries:
            lines.append(
                f"| {row['arrival_pattern']} | {row['arrival_rate_tps']:.1f} | "
                f"{row['calibrated_service_time_us']:.2f} | {row['simulated_tps']:.2f} | "
                f"{row['mean_sim_latency_ms']:.3f} | {row['p99_sim_latency_ms']:.3f} | "
                f"{row['max_queue_length']} |"
            )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_benchmark_suite(config_path: Path | None = None, quick: bool = False) -> dict[str, Any]:
    """Execute the Phase 1 benchmark suite and export all CSV/JSON/YAML/MD artifacts."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "phase1.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    if quick:
        cfg["experiment"]["random_seeds"] = [42, 43]
        cfg["experiment"]["repetitions"] = 2
        cfg["workload"]["transaction_volumes"] = [500, 1000]
        cfg["workload"]["profile_comparison_volume"] = 500
        cfg["workload"]["sensitivity_volume"] = 500
        cfg["workload"]["invalid_workload_volume"] = 500
        cfg["mode_b_simulation"]["volume"] = 500
        cfg["mode_b_simulation"]["arrival_rates_tps"] = [500.0, 2000.0]

    output_dir = PROJECT_ROOT / cfg["paths"]["output_dir"]
    dataset_dir = PROJECT_ROOT / cfg["paths"]["dataset_dir"]
    for sub in ("raw", "aggregated", "figures", "logs", "reports"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Save exact effective configuration
    (output_dir / "experiment_config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )

    system_info = collect_system_information()
    (output_dir / "system_information.json").write_text(
        json.dumps(system_info, indent=2), encoding="utf-8"
    )

    seeds: list[int] = list(cfg["experiment"]["random_seeds"])
    volumes: list[int] = list(cfg["workload"]["transaction_volumes"])
    bc_default: int = int(cfg["blockchain"]["block_capacity"])
    bc_list: list[int] = list(cfg["blockchain"]["block_capacity_sensitivity"])
    mempool_cap: int = int(cfg["blockchain"]["mempool_capacity"])
    num_accounts: int = int(cfg["blockchain"]["num_accounts"])
    initial_bal: int = int(cfg["blockchain"]["initial_balance"])
    min_amt: int = int(cfg["blockchain"]["min_amount"])
    max_amt: int = int(cfg["blockchain"]["max_amount"])
    fee: int = int(cfg["blockchain"]["transaction_fee"])
    arrival_rate: float = float(cfg["workload"]["arrival_rate_tps"])
    arrival_pattern: str = str(cfg["workload"]["arrival_pattern"])
    sample_interval: float = float(cfg["monitoring"]["sample_interval_s"])
    save_latency_seed: int = int(cfg["monitoring"]["save_latency_seed"])
    persist_workloads: bool = bool(cfg["workload"].get("persist_workloads", True))
    persist_max_vol: int = int(cfg["workload"].get("persist_max_volume", 10000))

    # Warm-up run (excluded from reported benchmark statistics)
    warmup_n = int(cfg["experiment"].get("warmup_transactions", 100))
    if warmup_n > 0:
        print(f"[Warm-up] Running {warmup_n} transactions (excluded from results)...")
        warmup_wl = generate_synthetic_workload(
            num_transactions=warmup_n,
            seed=seeds[0],
            profile="uniform",
            num_accounts=min(num_accounts, 200),
            initial_balance=initial_bal,
            min_amount=min_amt,
            max_amount=max_amt,
            fee=fee,
        )
        run_offline_benchmark(
            warmup_wl,
            block_capacity=bc_default,
            experiment_suite="warmup",
            record_per_tx_details=False,
            verify_integrity=True,
            verify_state_replay=False,
        )

    raw_rows: list[dict[str, Any]] = []
    tx_latency_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    rejection_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []

    # Cache derived Ed25519 keypairs per seed for clean speed without affecting determinism
    from blockchain.account import derive_test_keypair

    kp_cache_by_seed: dict[int, list[Any]] = {}

    def get_kps(seed: int) -> list[Any]:
        if seed not in kp_cache_by_seed:
            kp_cache_by_seed[seed] = [derive_test_keypair(seed=seed, index=i) for i in range(num_accounts)]
        return kp_cache_by_seed[seed]

    def execute_and_collect(
        suite: str,
        profile: str,
        n_tx: int,
        seed: int,
        bc: int,
        record_tx: bool,
        save_blocks: bool,
        persist_this: bool,
    ) -> dict[str, Any]:
        wl = generate_synthetic_workload(
            num_transactions=n_tx,
            seed=seed,
            profile=profile,
            num_accounts=num_accounts,
            initial_balance=initial_bal,
            min_amount=min_amt,
            max_amount=max_amt,
            fee=fee,
            arrival_rate_tps=arrival_rate,
            arrival_pattern=arrival_pattern,
            hotspot_fraction=float(cfg["workload"]["hotspot_fraction"]),
            hotspot_tx_share=float(cfg["workload"]["hotspot_tx_share"]),
            high_conflict_accounts=int(cfg["workload"]["high_conflict_accounts"]),
            invalid_ratios=cfg["workload"].get("invalid_ratios"),
            keypair_cache=get_kps(seed),
        )
        persisted_path = None
        if persist_workloads and persist_this and n_tx <= persist_max_vol:
            persisted_path = str(save_workload_jsonl(wl, dataset_dir).relative_to(PROJECT_ROOT))
        entry = dict(wl.metadata)
        entry["persisted_file"] = persisted_path
        manifest_entries.append(entry)

        # Replay full state for up to 10k in every run, and on canonical seed for larger runs
        replay_flag = (n_tx <= 10_000) or (seed == save_latency_seed)
        row, txs, blks, rejs, ress = run_offline_benchmark(
            wl,
            block_capacity=bc,
            mempool_capacity=mempool_cap,
            experiment_suite=suite,
            sample_interval_s=sample_interval,
            record_per_tx_details=record_tx,
            verify_integrity=True,
            verify_state_replay=replay_flag,
        )
        raw_rows.append(row)
        if record_tx:
            tx_latency_rows.extend(txs)
        if save_blocks:
            block_rows.extend(blks)
        rejection_rows.extend(rejs)
        resource_rows.extend(ress)
        print(
            f"  [{suite}] profile={profile} n={n_tx:,} bc={bc} seed={seed} -> "
            f"TPS={row['tps']:.1f}, elapsed={row['elapsed_s']:.4f}s, "
            f"committed={row['committed_tx']:,}, rejected={row['rejected_tx']}, "
            f"integrity={row['integrity_ok']}, supply={row['supply_conserved']}"
        )
        return row

    # 1. Main volume scaling matrix (uniform, block_capacity=100, all seeds)
    print("\n[Suite 1] Main volume scaling (uniform)...")
    for vol in volumes:
        for seed in seeds:
            is_canon = seed == save_latency_seed
            execute_and_collect(
                suite="main_volume_scaling",
                profile="uniform",
                n_tx=vol,
                seed=seed,
                bc=bc_default,
                record_tx=is_canon,
                save_blocks=is_canon,
                persist_this=is_canon,
            )

    # 2. Workload profile comparison (uniform, hotspot, high_conflict)
    prof_vol = int(cfg["workload"]["profile_comparison_volume"])
    print(f"\n[Suite 2] Workload profile comparison (n={prof_vol:,})...")
    for profile in cfg["workload"]["profiles"]:
        if profile == "uniform" and prof_vol in volumes:
            # Reuse exact main suite rows for uniform at prof_vol to avoid duplicate work
            for r in [x for x in raw_rows if x["experiment_suite"] == "main_volume_scaling" and x["num_transactions"] == prof_vol]:
                copy_r = dict(r)
                copy_r["experiment_suite"] = "workload_profile_comparison"
                copy_r["run_id"] = f"workload_profile_comparison_{r['workload_id']}_bc{r['block_capacity']}"
                raw_rows.append(copy_r)
            continue
        for seed in seeds:
            execute_and_collect(
                suite="workload_profile_comparison",
                profile=profile,
                n_tx=prof_vol,
                seed=seed,
                bc=bc_default,
                record_tx=(seed == save_latency_seed),
                save_blocks=False,
                persist_this=(seed == save_latency_seed),
            )

    # 3. Block capacity sensitivity analysis
    sens_vol = int(cfg["workload"]["sensitivity_volume"])
    print(f"\n[Suite 3] Block capacity sensitivity (n={sens_vol:,})...")
    for bc in bc_list:
        for seed in seeds:
            execute_and_collect(
                suite="block_capacity_sensitivity",
                profile="uniform",
                n_tx=sens_vol,
                seed=seed,
                bc=bc,
                record_tx=False,
                save_blocks=(seed == save_latency_seed),
                persist_this=False,
            )

    # 4. Separate invalid transaction workload verification
    inv_vol = int(cfg["workload"]["invalid_workload_volume"])
    print(f"\n[Suite 4] Invalid transaction workload verification (n={inv_vol:,})...")
    invalid_summary = execute_and_collect(
        suite="invalid_workload_verification",
        profile="invalid",
        n_tx=inv_vol,
        seed=save_latency_seed,
        bc=bc_default,
        record_tx=False,
        save_blocks=False,
        persist_this=True,
    )

    # 5. Mode B — SimPy arrival-driven discrete-event simulation
    mode_b_summaries: list[dict[str, Any]] = []
    mode_b_traces: list[dict[str, Any]] = []
    if cfg.get("mode_b_simulation", {}).get("enabled", False):
        print("\n[Mode B] SimPy arrival-driven simulation (SIMULATED metrics)...")
        main_10k_rows = [
            r for r in raw_rows
            if r["experiment_suite"] == "main_volume_scaling"
            and r["num_transactions"] == (1000 if quick else 10000)
        ]
        if main_10k_rows:
            mean_tps = float(np.mean([r["tps"] for r in main_10k_rows]))
            calibrated_service_s = 1.0 / max(1.0, mean_tps)
        else:
            calibrated_service_s = 1.0 / 1000.0

        mb_vol = int(cfg["mode_b_simulation"]["volume"])
        mb_seed = int(cfg["mode_b_simulation"]["seed"])
        for pattern in cfg["mode_b_simulation"]["arrival_patterns"]:
            for rate in cfg["mode_b_simulation"]["arrival_rates_tps"]:
                rng = np.random.default_rng(mb_seed)
                from experiments.workload_generator import _generate_arrival_times

                arrs = _generate_arrival_times(rng, mb_vol, float(rate), pattern).tolist()
                mb_sum, mb_trace = run_mode_b_simpy_simulation(
                    arrival_times=arrs,
                    calibrated_service_time_s=calibrated_service_s,
                    block_capacity=bc_default,
                    arrival_pattern=pattern,
                    arrival_rate_tps=float(rate),
                    seed=mb_seed,
                )
                mode_b_summaries.append(mb_sum)
                for pt in mb_trace:
                    mode_b_traces.append(
                        {
                            "arrival_pattern": pattern,
                            "arrival_rate_tps": float(rate),
                            "num_transactions": mb_vol,
                            **pt,
                        }
                    )
                print(
                    f"  [Mode B SIMULATED] pattern={pattern} rate={rate:.0f} TPS -> "
                    f"sim_tps={mb_sum['simulated_tps']:.1f}, max_q={mb_sum['max_queue_length']}"
                )

    # Export datasets & results
    raw_df = pd.DataFrame(raw_rows)
    summary_df = aggregate_benchmark_dataframe(raw_df)

    raw_df.to_csv(output_dir / "raw" / "baseline_benchmark_raw.csv", index=False)
    summary_df.to_csv(output_dir / "aggregated" / "baseline_benchmark_summary.csv", index=False)
    pd.DataFrame(tx_latency_rows).to_csv(output_dir / "raw" / "transaction_latency.csv", index=False)
    pd.DataFrame(block_rows).to_csv(output_dir / "raw" / "block_metrics.csv", index=False)
    pd.DataFrame(resource_rows).to_csv(output_dir / "raw" / "resource_usage.csv", index=False)
    pd.DataFrame(rejection_rows).to_csv(output_dir / "raw" / "transaction_rejections.csv", index=False)
    if mode_b_traces:
        pd.DataFrame(mode_b_traces).to_csv(output_dir / "raw" / "mode_b_queue_trace.csv", index=False)

    manifest_path = write_workload_manifest(manifest_entries, dataset_dir)
    report_path = _write_phase1_report(
        output_dir=output_dir,
        system_info=system_info,
        summary_df=summary_df,
        raw_df=raw_df,
        mode_b_summaries=mode_b_summaries,
        invalid_summary=invalid_summary,
    )

    baseline_json = {
        "schema_version": "1.0",
        "experiment_name": cfg["experiment"]["name"],
        "group": "G1",
        "quick_mode": quick,
        "synthetic_workloads": True,
        "system_information": system_info,
        "main_summary": summary_df.to_dict(orient="records"),
        "mode_b_simulated_summary": mode_b_summaries,
        "invalid_workload_verification": invalid_summary,
        "workload_manifest_path": str(manifest_path.relative_to(PROJECT_ROOT)),
        "report_path": str(report_path.relative_to(PROJECT_ROOT)),
    }
    (output_dir / "aggregated" / "baseline_results.json").write_text(
        json.dumps(baseline_json, indent=2), encoding="utf-8"
    )
    print(f"\nPhase 1 benchmark outputs written to: {output_dir}")
    return baseline_json
