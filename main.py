"""Command-line interface for the Q-BlockOpt research framework."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent


def _cmd_simulate(args: argparse.Namespace) -> int:
    from experiments.benchmark import run_offline_benchmark
    from experiments.workload_generator import generate_synthetic_workload

    print(
        f"Running sequential G1 simulation: profile={args.profile}, "
        f"transactions={args.transactions:,}, block_capacity={args.block_capacity}, "
        f"seed={args.seed} (SYNTHETIC workload)..."
    )
    wl = generate_synthetic_workload(
        num_transactions=args.transactions,
        seed=args.seed,
        profile=args.profile,
        num_accounts=args.accounts,
    )
    row, _, _, _, _ = run_offline_benchmark(
        wl,
        block_capacity=args.block_capacity,
        experiment_suite="cli_simulation",
        record_per_tx_details=True,
        verify_integrity=True,
        verify_state_replay=True,
    )
    print(json.dumps(row, indent=2))
    return 0 if row["integrity_ok"] and row["supply_conserved"] else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from experiments.benchmark import run_benchmark_suite

    config_path = Path(args.config) if args.config else PROJECT_ROOT / "config" / "phase1.yaml"
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}", file=sys.stderr)
        return 1
    run_benchmark_suite(config_path=config_path, quick=bool(args.quick))
    return 0


def _cmd_analyse(args: argparse.Namespace) -> int:
    if args.phase != 1:
        print(f"Phase {args.phase} analysis is not yet implemented (planned).", file=sys.stderr)
        return 1
    from experiments.visualisation import generate_phase1_figures

    results_dir = PROJECT_ROOT / "results" / "phase1"
    saved = generate_phase1_figures(results_dir=results_dir)
    print(f"Phase 1 analysis complete. Generated {len(saved)} plot files.")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    if args.phase != 1:
        print(f"Phase {args.phase} validation is not yet implemented (planned).", file=sys.stderr)
        return 1
    import pandas as pd

    results_dir = PROJECT_ROOT / "results" / "phase1"
    required = [
        results_dir / "raw" / "baseline_benchmark_raw.csv",
        results_dir / "aggregated" / "baseline_benchmark_summary.csv",
        results_dir / "raw" / "transaction_latency.csv",
        results_dir / "raw" / "block_metrics.csv",
        results_dir / "raw" / "resource_usage.csv",
        results_dir / "raw" / "transaction_rejections.csv",
        results_dir / "experiment_config.yaml",
        results_dir / "system_information.json",
        results_dir / "aggregated" / "baseline_results.json",
        results_dir / "reports" / "phase1_report.md",
        PROJECT_ROOT / "datasets" / "simulation" / "phase1" / "workload_manifest.json",
    ]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required if not p.exists()]
    if missing:
        print("VALIDATION FAILED — Missing outputs:", missing, file=sys.stderr)
        return 1

    raw_df = pd.read_csv(results_dir / "raw" / "baseline_benchmark_raw.csv")
    all_integrity = bool(raw_df["integrity_ok"].all())
    all_supply = bool(raw_df["supply_conserved"].all())
    fig_pngs = list((results_dir / "figures").glob("*.png"))
    fig_pdfs = list((results_dir / "figures").glob("*.pdf"))

    report = {
        "phase": 1,
        "required_files_present": True,
        "total_benchmark_runs": int(len(raw_df)),
        "all_integrity_ok": all_integrity,
        "all_supply_conserved": all_supply,
        "figure_png_count": len(fig_pngs),
        "figure_pdf_count": len(fig_pdfs),
        "validation_passed": bool(all_integrity and all_supply and len(fig_pngs) >= 12),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["validation_passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for Q-BlockOpt."""
    parser = argparse.ArgumentParser(
        prog="Q-BlockOpt",
        description="Quantum Machine Learning-Based Optimisation of Blockchain Transaction Processing.",
    )
    parser.add_argument("--version", action="version", version="Q-BlockOpt 0.1.0 (Phase 1)")
    subparsers = parser.add_subparsers(dest="command")

    p_sim = subparsers.add_parser("simulate", help="Run a single sequential G1 simulation.")
    p_sim.add_argument("--transactions", type=int, default=1000)
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--block-capacity", type=int, default=100)
    p_sim.add_argument("--accounts", type=int, default=1000)
    p_sim.add_argument(
        "--profile",
        choices=("uniform", "hotspot", "high_conflict", "invalid"),
        default="uniform",
    )
    p_sim.set_defaults(func=_cmd_simulate)

    p_bench = subparsers.add_parser("benchmark", help="Run Phase 1 baseline benchmark suite.")
    p_bench.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    p_bench.add_argument("--quick", action="store_true", help="Run a small rapid verification suite.")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_ana = subparsers.add_parser("analyse", help="Generate Phase 1 figures from exported results.")
    p_ana.add_argument("--phase", type=int, default=1)
    p_ana.set_defaults(func=_cmd_analyse)

    p_val = subparsers.add_parser("validate", help="Validate exported Phase 1 artifacts and integrity.")
    p_val.add_argument("--phase", type=int, default=1)
    p_val.set_defaults(func=_cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the Q-BlockOpt CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        print(
            "Q-BlockOpt Phase 1 ready. Use `--help` to view `simulate`, "
            "`benchmark`, `analyse`, and `validate` commands."
        )
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
