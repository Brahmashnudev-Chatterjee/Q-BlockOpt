"""Command-line interface for Q-BlockOpt (Phases 1, 2 & 3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent


def _cmd_simulate(args: argparse.Namespace) -> int:
    from experiments.workload_generator import generate_synthetic_workload
    from parallel.config import ExecutionBackend, ParallelConfig, ParallelStrategy

    group = args.group.upper()
    wl = generate_synthetic_workload(
        num_transactions=args.transactions,
        seed=args.seed,
        profile=args.profile,
        num_accounts=args.accounts,
    )
    cap = args.batch_size if args.batch_size is not None else args.block_capacity
    if group == "G1":
        from experiments.benchmark import run_offline_benchmark

        row, _, _, _, _ = run_offline_benchmark(wl, block_capacity=cap, experiment_suite="cli_simulation", verify_integrity=True, verify_state_replay=True)
        print(json.dumps(row, indent=2))
        return 0 if row["integrity_ok"] and row["supply_conserved"] else 1
    if group == "G2":
        from experiments.benchmark_phase2 import run_g2_matched

        row, _, _, _, _, _ = run_g2_matched(wl, capacity=cap, compression_level=args.compression_level, mempool_capacity=max(200_000, args.transactions * 2), suite="cli_simulation", run_audit=True)
        print(json.dumps(row, indent=2))
        return 0 if row["integrity_ok"] and row["supply_conserved"] else 1
    if group == "G3":
        from experiments.benchmark_phase3 import run_g3

        p_cfg = ParallelConfig(workers=args.workers, backend=ExecutionBackend(args.backend), strategy=ParallelStrategy(args.strategy), chunk_size=args.chunk_size, window_size=args.window_size)
        row, _, _ = run_g3(wl, cap, max(200_000, args.transactions * 2), p_cfg, "cli_simulation")
        print(json.dumps(row, indent=2))
        return 0 if row["integrity_ok"] and row["supply_conserved"] else 1
    if group == "G2_G3":
        from experiments.benchmark_phase3 import run_g2_g3

        p_cfg = ParallelConfig(workers=args.workers, backend=ExecutionBackend(args.backend), strategy=ParallelStrategy(args.strategy), chunk_size=args.chunk_size, window_size=args.window_size)
        row = run_g2_g3(wl, cap, args.compression_level, max(200_000, args.transactions * 2), p_cfg, "cli_simulation")
        print(json.dumps(row, indent=2))
        return 0 if row["integrity_ok"] and row["supply_conserved"] else 1
    print(f"Group {group} not implemented.", file=sys.stderr)
    return 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    if args.phase == 1:
        from experiments.benchmark import run_benchmark_suite

        cfg = Path(args.config) if args.config else PROJECT_ROOT / "config" / "phase1.yaml"
        run_benchmark_suite(config_path=cfg, quick=bool(args.quick))
        return 0
    if args.phase == 2:
        from experiments.benchmark_phase2 import run_phase2_benchmark_suite

        cfg = Path(args.config) if args.config else PROJECT_ROOT / "config" / "phase2.yaml"
        run_phase2_benchmark_suite(config_path=cfg, quick=bool(args.quick))
        return 0
    if args.phase == 3:
        from experiments.benchmark_phase3 import run_phase3_benchmark_suite

        cfg = Path(args.config) if args.config else PROJECT_ROOT / "config" / "phase3.yaml"
        run_phase3_benchmark_suite(config_path=cfg, quick=bool(args.quick), pilot_only=bool(args.pilot))
        return 0
    print(f"Phase {args.phase} not implemented.", file=sys.stderr)
    return 1


def _cmd_analyse(args: argparse.Namespace) -> int:
    if args.phase == 1:
        from experiments.visualisation import generate_phase1_figures

        generate_phase1_figures(PROJECT_ROOT / "results" / "phase1")
        return 0
    if args.phase == 2:
        from experiments.visualisation_phase2 import generate_phase2_figures

        generate_phase2_figures(PROJECT_ROOT / "results" / "phase2")
        return 0
    if args.phase == 3:
        from experiments.visualisation_phase3 import generate_phase3_figures

        generate_phase3_figures(PROJECT_ROOT / "results" / "phase3")
        return 0
    print(f"Phase {args.phase} not implemented.", file=sys.stderr)
    return 1


def _cmd_validate(args: argparse.Namespace) -> int:
    if args.phase == 1:
        p = PROJECT_ROOT / "results" / "phase1" / "reports" / "methodology_addendum.md"
        ok = p.exists()
        print(json.dumps({"phase": 1, "validation_passed": ok}, indent=2))
        return 0 if ok else 1
    if args.phase == 2:
        rj = json.loads((PROJECT_ROOT / "results" / "phase2" / "aggregated" / "phase2_results.json").read_text(encoding="utf-8"))
        ok = bool(rj.get("all_states_equal") and rj.get("all_fault_checks_passed"))
        print(json.dumps({"phase": 2, "validation_passed": ok, "all_states_equal": rj.get("all_states_equal"), "all_fault_checks_passed": rj.get("all_fault_checks_passed")}, indent=2))
        return 0 if ok else 1
    if args.phase == 3:
        p3 = PROJECT_ROOT / "results" / "phase3"
        rj_path = p3 / "aggregated" / "phase3_results.json"
        if not rj_path.exists():
            print("Missing phase3_results.json", file=sys.stderr)
            return 1
        rj = json.loads(rj_path.read_text(encoding="utf-8"))
        pngs = list((p3 / "figures").glob("*.png"))
        pdfs = list((p3 / "figures").glob("*.pdf"))
        ok = bool(rj.get("all_states_equal") and rj.get("all_fault_checks_passed") and len(pngs) >= 20)
        print(json.dumps({"phase": 3, "validation_passed": ok, "all_states_equal": rj.get("all_states_equal"), "all_fault_checks_passed": rj.get("all_fault_checks_passed"), "figure_png_count": len(pngs), "figure_pdf_count": len(pdfs)}, indent=2))
        return 0 if ok else 1
    print(f"Phase {args.phase} not implemented.", file=sys.stderr)
    return 1


def _cmd_compare(args: argparse.Namespace) -> int:
    import pandas as pd

    gset = {g.upper() for g in args.groups}
    if gset == {"G1", "G2"}:
        df = pd.read_csv(PROJECT_ROOT / "results" / "phase2" / "aggregated" / "paired_comparison.csv")
        print(df.to_string(index=False))
        return 0
    if gset == {"G1", "G2", "G3", "G2_G3"}:
        df = pd.read_csv(PROJECT_ROOT / "results" / "phase3" / "aggregated" / "group_comparison.csv")
        print(df.to_string(index=False))
        return 0
    print(f"Unsupported group set: {args.groups}", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="Q-BlockOpt", description="Q-BlockOpt Research Framework CLI.")
    parser.add_argument("--version", action="version", version="Q-BlockOpt 0.3.0 (Phase 3)")
    sub = parser.add_subparsers(dest="command")

    ps = sub.add_parser("simulate", help="Run a single simulation (G1, G2, G3, or G2_G3).")
    ps.add_argument("--group", default="G1", choices=("G1", "G2", "G3", "G2_G3"))
    ps.add_argument("--transactions", type=int, default=1000)
    ps.add_argument("--seed", type=int, default=42)
    ps.add_argument("--block-capacity", type=int, default=100)
    ps.add_argument("--batch-size", type=int, default=None)
    ps.add_argument("--compression-level", type=int, default=6)
    ps.add_argument("--workers", type=int, default=4)
    ps.add_argument("--backend", default="thread", choices=("sequential", "thread", "process"))
    ps.add_argument("--strategy", default="P1", choices=("P0", "P1", "P2", "P3"))
    ps.add_argument("--chunk-size", type=int, default=64)
    ps.add_argument("--window-size", type=int, default=500)
    ps.add_argument("--accounts", type=int, default=1000)
    ps.add_argument("--profile", choices=("uniform", "hotspot", "high_conflict", "invalid"), default="uniform")
    ps.set_defaults(func=_cmd_simulate)

    pb = sub.add_parser("benchmark", help="Run Phase 1, 2, or 3 benchmarks.")
    pb.add_argument("--phase", type=int, default=3)
    pb.add_argument("--config", type=str, default=None)
    pb.add_argument("--quick", action="store_true")
    pb.add_argument("--pilot", action="store_true")
    pb.set_defaults(func=_cmd_benchmark)

    pa = sub.add_parser("analyse", help="Generate phase figures.")
    pa.add_argument("--phase", type=int, default=3)
    pa.set_defaults(func=_cmd_analyse)

    pv = sub.add_parser("validate", help="Validate phase outputs and integrity.")
    pv.add_argument("--phase", type=int, default=3)
    pv.set_defaults(func=_cmd_validate)

    pc = sub.add_parser("compare", help="Print paired group comparisons.")
    pc.add_argument("--groups", nargs="+", required=True)
    pc.set_defaults(func=_cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command is None:
        print("Q-BlockOpt Phase 3 ready. Run `--help` for commands.")
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
