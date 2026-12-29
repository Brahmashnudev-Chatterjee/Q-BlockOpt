"""Command-line interface for the Q-BlockOpt research framework (Phases 1 & 2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent


def _cmd_simulate(args: argparse.Namespace) -> int:
    from experiments.workload_generator import generate_synthetic_workload

    group = args.group.upper()
    wl = generate_synthetic_workload(
        num_transactions=args.transactions,
        seed=args.seed,
        profile=args.profile,
        num_accounts=args.accounts,
    )
    if group == "G1":
        from experiments.benchmark import run_offline_benchmark

        cap = args.batch_size if args.batch_size is not None else args.block_capacity
        print(f"Running sequential G1 simulation: profile={args.profile}, n={args.transactions:,}, block_cap={cap}, seed={args.seed}...")
        row, _, _, _, _ = run_offline_benchmark(
            wl, block_capacity=cap, experiment_suite="cli_simulation",
            record_per_tx_details=True, verify_integrity=True, verify_state_replay=True,
        )
        print(json.dumps(row, indent=2))
        return 0 if row["integrity_ok"] and row["supply_conserved"] else 1
    if group == "G2":
        from experiments.benchmark_phase2 import run_g2_matched

        cap = args.batch_size if args.batch_size is not None else args.block_capacity
        print(f"Running rollup-inspired G2 simulation: profile={args.profile}, n={args.transactions:,}, batch_size={cap}, zlib={args.compression_level}, seed={args.seed}...")
        row, _, _, _, _, _ = run_g2_matched(
            wl, capacity=cap, compression_level=args.compression_level,
            mempool_capacity=max(200_000, args.transactions * 2),
            suite="cli_simulation", record_per_tx_details=True, run_audit=True,
        )
        print(json.dumps(row, indent=2))
        return 0 if row["integrity_ok"] and row["supply_conserved"] else 1
    print(f"Group {group} is not yet implemented (planned).", file=sys.stderr)
    return 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    if args.phase == 1:
        from experiments.benchmark import run_benchmark_suite

        cfg_path = Path(args.config) if args.config else PROJECT_ROOT / "config" / "phase1.yaml"
        if not cfg_path.exists():
            print(f"ERROR: Config file not found: {cfg_path}", file=sys.stderr)
            return 1
        run_benchmark_suite(config_path=cfg_path, quick=bool(args.quick))
        return 0
    if args.phase == 2:
        from experiments.benchmark_phase2 import run_phase2_benchmark_suite

        cfg_path = Path(args.config) if args.config else PROJECT_ROOT / "config" / "phase2.yaml"
        if not cfg_path.exists():
            print(f"ERROR: Config file not found: {cfg_path}", file=sys.stderr)
            return 1
        run_phase2_benchmark_suite(config_path=cfg_path, quick=bool(args.quick))
        return 0
    print(f"Phase {args.phase} benchmarks are not yet implemented (planned).", file=sys.stderr)
    return 1


def _cmd_analyse(args: argparse.Namespace) -> int:
    if args.phase == 1:
        from experiments.visualisation import generate_phase1_figures

        saved = generate_phase1_figures(results_dir=PROJECT_ROOT / "results" / "phase1")
        print(f"Phase 1 analysis complete. Generated {len(saved)} plot files.")
        return 0
    if args.phase == 2:
        from experiments.visualisation_phase2 import generate_phase2_figures

        saved = generate_phase2_figures(results_dir=PROJECT_ROOT / "results" / "phase2")
        print(f"Phase 2 analysis complete. Generated {len(saved)} plot files.")
        return 0
    print(f"Phase {args.phase} analysis is not yet implemented (planned).", file=sys.stderr)
    return 1


def _cmd_validate(args: argparse.Namespace) -> int:
    import pandas as pd

    if args.phase == 1:
        results_dir = PROJECT_ROOT / "results" / "phase1"
        required = [
            results_dir / "raw" / "baseline_benchmark_raw.csv",
            results_dir / "aggregated" / "baseline_benchmark_summary.csv",
            results_dir / "raw" / "block_metrics.csv",
            results_dir / "raw" / "resource_usage.csv",
            results_dir / "experiment_config.yaml",
            results_dir / "system_information.json",
            results_dir / "aggregated" / "baseline_results.json",
            results_dir / "reports" / "phase1_report.md",
            results_dir / "reports" / "methodology_addendum.md",
        ]
        missing = [str(p.relative_to(PROJECT_ROOT)) for p in required if not p.exists()]
        if missing:
            print("VALIDATION FAILED — Missing Phase 1 outputs:", missing, file=sys.stderr)
            return 1
        raw_df = pd.read_csv(results_dir / "raw" / "baseline_benchmark_raw.csv")
        report = {
            "phase": 1,
            "required_files_present": True,
            "total_benchmark_runs": int(len(raw_df)),
            "all_integrity_ok": bool(raw_df["integrity_ok"].all()),
            "all_supply_conserved": bool(raw_df["supply_conserved"].all()),
            "validation_passed": bool(raw_df["integrity_ok"].all() and raw_df["supply_conserved"].all()),
        }
        print(json.dumps(report, indent=2))
        return 0 if report["validation_passed"] else 1

    if args.phase == 2:
        results_dir = PROJECT_ROOT / "results" / "phase2"
        required = [
            results_dir / "raw" / "g1_g2_benchmark_raw.csv",
            results_dir / "aggregated" / "g1_g2_benchmark_summary.csv",
            results_dir / "aggregated" / "paired_comparison.csv",
            results_dir / "raw" / "batch_metrics.csv",
            results_dir / "raw" / "compression_metrics.csv",
            results_dir / "raw" / "settlement_metrics.csv",
            results_dir / "raw" / "transaction_latency.csv",
            results_dir / "raw" / "resource_usage.csv",
            results_dir / "aggregated" / "state_consistency.csv",
            results_dir / "raw" / "mode_b_queue_trace.csv",
            results_dir / "aggregated" / "phase2_results.json",
            results_dir / "experiment_config.yaml",
            results_dir / "system_information.json",
            results_dir / "reports" / "phase2_report.md",
            PROJECT_ROOT / "datasets" / "simulation" / "phase2" / "workload_manifest.json",
        ]
        missing = [str(p.relative_to(PROJECT_ROOT)) for p in required if not p.exists()]
        if missing:
            print("VALIDATION FAILED — Missing Phase 2 outputs:", missing, file=sys.stderr)
            return 1
        res_json = json.loads((results_dir / "aggregated" / "phase2_results.json").read_text(encoding="utf-8"))
        fig_pngs = list((results_dir / "figures").glob("*.png"))
        fig_pdfs = list((results_dir / "figures").glob("*.pdf"))
        report = {
            "phase": 2,
            "required_files_present": True,
            "all_states_equal": bool(res_json.get("all_states_equal")),
            "all_fault_checks_passed": bool(res_json.get("all_fault_checks_passed")),
            "figure_png_count": len(fig_pngs),
            "figure_pdf_count": len(fig_pdfs),
            "validation_passed": bool(
                res_json.get("all_states_equal")
                and res_json.get("all_fault_checks_passed")
                and len(fig_pngs) >= 16
            ),
        }
        print(json.dumps(report, indent=2))
        return 0 if report["validation_passed"] else 1

    print(f"Phase {args.phase} validation is not yet implemented (planned).", file=sys.stderr)
    return 1


def _cmd_compare(args: argparse.Namespace) -> int:
    groups = [g.upper() for g in args.groups]
    if set(groups) != {"G1", "G2"}:
        print("Only `--groups G1 G2` is currently implemented.", file=sys.stderr)
        return 1
    import pandas as pd

    paired_path = PROJECT_ROOT / "results" / "phase2" / "aggregated" / "paired_comparison.csv"
    if not paired_path.exists():
        print("ERROR: Missing paired_comparison.csv. Run `python main.py benchmark --phase 2` first.", file=sys.stderr)
        return 1
    df = pd.read_csv(paired_path)
    cols = [
        "experiment_suite", "workload_profile", "num_transactions", "capacity",
        "g1_tps_mean", "g2_tps_mean", "tps_improvement_pct_mean",
        "speedup_mean", "settlement_op_reduction_pct", "data_size_reduction_pct", "all_states_equal",
    ]
    print(df[cols].to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for Q-BlockOpt."""
    parser = argparse.ArgumentParser(
        prog="Q-BlockOpt",
        description="Quantum Machine Learning-Based Optimisation of Blockchain Transaction Processing.",
    )
    parser.add_argument("--version", action="version", version="Q-BlockOpt 0.2.0 (Phase 2)")
    subparsers = parser.add_subparsers(dest="command")

    p_sim = subparsers.add_parser("simulate", help="Run a single G1 or G2 simulation.")
    p_sim.add_argument("--group", default="G1", choices=("G1", "G2"))
    p_sim.add_argument("--transactions", type=int, default=1000)
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--block-capacity", type=int, default=100)
    p_sim.add_argument("--batch-size", type=int, default=None)
    p_sim.add_argument("--compression-level", type=int, default=6)
    p_sim.add_argument("--accounts", type=int, default=1000)
    p_sim.add_argument("--profile", choices=("uniform", "hotspot", "high_conflict", "invalid"), default="uniform")
    p_sim.set_defaults(func=_cmd_simulate)

    p_bench = subparsers.add_parser("benchmark", help="Run Phase 1 or Phase 2 benchmark suite.")
    p_bench.add_argument("--phase", type=int, default=1)
    p_bench.add_argument("--config", type=str, default=None)
    p_bench.add_argument("--quick", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_ana = subparsers.add_parser("analyse", help="Generate figures from exported results.")
    p_ana.add_argument("--phase", type=int, default=1)
    p_ana.set_defaults(func=_cmd_analyse)

    p_val = subparsers.add_parser("validate", help="Validate exported artifacts and integrity.")
    p_val.add_argument("--phase", type=int, default=1)
    p_val.set_defaults(func=_cmd_validate)

    p_cmp = subparsers.add_parser("compare", help="Display paired comparison across groups.")
    p_cmp.add_argument("--groups", nargs="+", required=True)
    p_cmp.set_defaults(func=_cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        print("Q-BlockOpt Phase 2 ready. Use `--help` to view available commands.")
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
