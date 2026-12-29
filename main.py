"""Command-line interface for Q-BlockOpt (Phases 1–4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve_topology(name: str):
    from network.config import TopologyType

    mapping = {
        "full_mesh": TopologyType.FULL_MESH,
        "ring": TopologyType.RING,
        "random": TopologyType.RANDOM,
        "erdos_renyi": TopologyType.RANDOM,
        "small_world": TopologyType.SMALL_WORLD,
        "watts_strogatz": TopologyType.SMALL_WORLD,
        "scale_free": TopologyType.SCALE_FREE,
        "barabasi_albert": TopologyType.SCALE_FREE,
    }
    if name not in mapping:
        raise ValueError(f"Unknown topology: {name!r}")
    return mapping[name]


def _cmd_simulate(args: argparse.Namespace) -> int:
    from experiments.workload_generator import generate_synthetic_workload
    from parallel.config import ExecutionBackend, ParallelConfig, ParallelStrategy

    group = args.group.upper()
    wl = generate_synthetic_workload(args.transactions, seed=args.seed, profile=args.profile, num_accounts=args.accounts)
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
    if group in ("G4", "G5"):
        from network.config import NetworkConfig, NetworkEnvironment, NetworkProtocol
        from network.integrated_blockchain import run_integrated_group

        topo = _resolve_topology(args.topology)
        ncfg = NetworkConfig.from_environment(
            NetworkEnvironment.MODERATE,
            nodes=args.nodes, topology=topo,
            protocol=NetworkProtocol.N4, seed=args.seed,
            bandwidth_mbps=args.bandwidth, fanout=args.fanout,
        )
        p_cfg = ParallelConfig(workers=args.workers, backend=ExecutionBackend(args.backend), strategy=ParallelStrategy(args.strategy), chunk_size=args.chunk_size, window_size=args.window_size)
        row = run_integrated_group(group, wl, ncfg, capacity=cap, compression_level=args.compression_level, parallel_cfg=p_cfg, log_ml_windows=True)
        row.pop("ml_feature_windows", None)
        print(json.dumps(row, indent=2))
        return 0 if row["integrity_ok"] and row["supply_conserved"] else 1
    print(f"Group {group} not implemented.", file=sys.stderr)
    return 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    if args.phase == 1:
        from experiments.benchmark import run_benchmark_suite

        run_benchmark_suite(Path(args.config) if args.config else PROJECT_ROOT / "config" / "phase1.yaml", quick=bool(args.quick))
        return 0
    if args.phase == 2:
        from experiments.benchmark_phase2 import run_phase2_benchmark_suite

        run_phase2_benchmark_suite(Path(args.config) if args.config else PROJECT_ROOT / "config" / "phase2.yaml", quick=bool(args.quick))
        return 0
    if args.phase == 3:
        from experiments.benchmark_phase3 import run_phase3_benchmark_suite

        run_phase3_benchmark_suite(Path(args.config) if args.config else PROJECT_ROOT / "config" / "phase3.yaml", quick=bool(args.quick), pilot_only=bool(args.pilot))
        return 0
    if args.phase == 4:
        from experiments.benchmark_phase4 import run_phase4_benchmark_suite

        run_phase4_benchmark_suite(Path(args.config) if args.config else PROJECT_ROOT / "config" / "phase4.yaml", quick=bool(args.quick), pilot_only=bool(args.pilot))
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
    if args.phase == 4:
        from experiments.visualisation_phase4 import generate_phase4_figures

        generate_phase4_figures(PROJECT_ROOT / "results" / "phase4")
        return 0
    if args.phase == 5:
        from experiments.visualisation_phase5 import generate_phase5_figures

        generate_phase5_figures()
        return 0
    return 1


def _cmd_dataset(args: argparse.Namespace) -> int:
    from experiments.benchmark_phase5 import run_phase5_pipeline

    run_phase5_pipeline(quick=bool(args.quick))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    if args.phase in (1, 2, 3):
        p = PROJECT_ROOT / "results" / f"phase{args.phase}" / "reports" / f"phase{args.phase}_report.md"
        ok = p.exists()
        print(json.dumps({"phase": args.phase, "validation_passed": ok}, indent=2))
        return 0 if ok else 1
    if args.phase == 4:
        p4 = PROJECT_ROOT / "results" / "phase4"
        rj_path = p4 / "aggregated" / "phase4_results.json"
        if not rj_path.exists():
            print("Missing phase4_results.json", file=sys.stderr)
            return 1
        rj = json.loads(rj_path.read_text(encoding="utf-8"))
        pngs = list((p4 / "figures").glob("*.png"))
        pdfs = list((p4 / "figures").glob("*.pdf"))
        ml_ok = (PROJECT_ROOT / "datasets" / "simulation" / "phase4" / "ml_observation_windows.csv").exists()
        ok = bool(rj.get("all_states_equal") and rj.get("all_fault_checks_passed") and len(pngs) >= 22 and ml_ok)
        print(json.dumps({"phase": 4, "validation_passed": ok, "all_states_equal": rj.get("all_states_equal"), "all_fault_checks_passed": rj.get("all_fault_checks_passed"), "figure_png_count": len(pngs), "figure_pdf_count": len(pdfs), "ml_features_logged": ml_ok}, indent=2))
        return 0 if ok else 1
    if args.phase == 5:
        p5 = PROJECT_ROOT / "results" / "phase5"
        rj_path = p5 / "aggregated" / "phase5_results.json"
        if not rj_path.exists():
            print("Missing phase5_results.json", file=sys.stderr)
            return 1
        rj = json.loads(rj_path.read_text(encoding="utf-8"))
        pngs = list((p5 / "figures").glob("*.png"))
        ok = bool(
            rj["validation"]["congestion"]["valid"]
            and rj["validation"]["action_outcome"]["valid"]
            and rj["leakage"]["leakage_free"]
            and len(pngs) >= 10
            and not rj["ml_training_performed"]
        )
        print(json.dumps({"phase": 5, "validation_passed": ok, "congestion_rows": rj["quality"]["congestion_rows"], "action_outcome_rows": rj["quality"]["action_outcome_rows"], "leakage_free": rj["leakage"]["leakage_free"], "figure_png_count": len(pngs)}, indent=2))
        return 0 if ok else 1
    if str(args.phase).lower() == "6b":
        r6 = PROJECT_ROOT / "results" / "phase6"
        req = [
            r6 / "audit" / "pretraining_corrections.json",
            r6 / "audit" / "seed_independence_audit.json",
            r6 / "audit" / "surrogate_dataset_lineage.json",
            r6 / "aggregated" / "default_model_metrics.csv",
            r6 / "raw" / "grouped_cv_results.csv",
            r6 / "predictions" / "validation_predictions.csv",
            r6 / "aggregated" / "resource_metrics.csv",
            r6 / "aggregated" / "per_class_metrics.csv",
            r6 / "aggregated" / "model_comparison.csv",
            r6 / "manifests" / "model_registry.json",
            r6 / "manifests" / "artifact_manifest.json",
            r6 / "reports" / "phase6b_report.md",
        ]
        missing = [str(x) for x in req if not x.exists()]
        pngs = list((r6 / "figures").glob("*.png"))
        sys_ok = True
        if (r6 / "system_information.json").exists():
            si = json.loads((r6 / "system_information.json").read_text(encoding="utf-8"))
            sys_ok = (not si.get("quantum_models_trained", True)) and (not si.get("reserved_test_accessed", True))
        ok = (not missing) and len(pngs) >= 12 and sys_ok
        print(json.dumps({"phase": "6b", "validation_passed": ok, "missing": missing, "figure_png_count": len(pngs), "quantum_free_and_no_test_access": sys_ok}, indent=2))
        return 0 if ok else 1
    if str(args.phase).lower() == "6c":
        r6c = PROJECT_ROOT / "results" / "phase6" / "phase6c"
        req = [
            r6c / "calibration_results.csv",
            r6c / "calibration_predictions.csv",
            r6c / "robustness_results.csv",
            r6c / "missing_telemetry_results.csv",
            r6c / "delayed_telemetry_results.csv",
            r6c / "development_stress_results.csv",
            r6c / "paired_model_comparison.csv",
            r6c / "bootstrap_confidence_intervals.csv",
            r6c / "classical_model_pareto.csv",
            r6c / "reports" / "phase6c_report.md",
            r6c / "manifests" / "phase6c_artifact_manifest.json",
        ]
        missing = [str(x) for x in req if not x.exists()]
        pngs = list((r6c / "figures").glob("*.png"))
        man_ok = False
        if (r6c / "manifests" / "phase6c_artifact_manifest.json").exists():
            m = json.loads((r6c / "manifests" / "phase6c_artifact_manifest.json").read_text(encoding="utf-8"))
            man_ok = (not m.get("quantum_models_trained", True)) and all(m.get("reserved_tests_verified_untouched", {}).values())
        ok = (not missing) and len(pngs) >= 10 and man_ok
        print(json.dumps({"phase": "6c", "validation_passed": ok, "missing": missing, "figure_png_count": len(pngs), "quantum_free_and_reserved_intact": man_ok}, indent=2))
        return 0 if ok else 1
    return 1


def _cmd_tune_classical(args: argparse.Namespace) -> int:
    from experiments.phase6c_tuning_ablation import run_tuning_and_default_vs_tuned

    res = run_tuning_and_default_vs_tuned()
    print(json.dumps({"search_summary": res["search_summary"], "best_params": res["best_params"]}, indent=2))
    return 0


def _cmd_train_classical(args: argparse.Namespace) -> int:
    from experiments.benchmark_phase6 import run_phase6b_training
    from experiments.classical_analysis import generate_phase6b_report
    from experiments.visualisation_phase6 import generate_phase6b_figures

    cfg_path = Path(args.config) if args.config else None
    res = run_phase6b_training(config_path=cfg_path, quick=bool(args.quick))
    if not args.quick:
        generate_phase6b_figures()
        generate_phase6b_report()
    print(json.dumps({"quick": res["quick"], "train_rows": res["train_rows"], "val_rows": res["val_rows"], "best_model": res["metrics"][0]["model"], "best_val_macro_f1": res["metrics"][0]["macro_f1"]}, indent=2))
    return 0


def _cmd_benchmark_classical(args: argparse.Namespace) -> int:
    if args.matched_subsets:
        from experiments.phase6c_tuning_ablation import run_matched_training_subsets

        df = run_matched_training_subsets()
        print(json.dumps({"matched_subsets_rows": len(df)}, indent=2))
        return 0
    if args.feature_ablation:
        from experiments.phase6c_tuning_ablation import run_feature_ablation_and_extended18

        print(json.dumps(run_feature_ablation_and_extended18(), indent=2))
        return 0
    if args.robustness:
        from experiments.benchmark_phase6c import generate_phase6c_report, run_phase6c_suite
        from experiments.visualisation_phase6c import generate_phase6c_figures

        res = run_phase6c_suite(run_tuning=False)
        generate_phase6c_figures()
        rep = generate_phase6c_report()
        print(json.dumps({"robustness_suite": True, "report": str(rep), "reserved_tests_untouched": res["reserved_tests_untouched"]}, indent=2))
        return 0

    from experiments.benchmark_phase6 import run_phase6b_training
    from experiments.classical_analysis import generate_phase6b_report
    from experiments.visualisation_phase6 import generate_phase6b_figures

    res = run_phase6b_training(quick=False)
    generate_phase6b_figures()
    rep = generate_phase6b_report()
    print(json.dumps({"development_benchmark": bool(args.development), "report": str(rep), "best_model": res["metrics"][0]["model"], "best_val_macro_f1": res["metrics"][0]["macro_f1"]}, indent=2))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    import pandas as pd

    gset = {g.upper() for g in args.groups}
    if gset == {"G1", "G2"}:
        print(pd.read_csv(PROJECT_ROOT / "results" / "phase2" / "aggregated" / "paired_comparison.csv").to_string(index=False))
        return 0
    if gset == {"G1", "G2", "G3", "G2_G3"}:
        print(pd.read_csv(PROJECT_ROOT / "results" / "phase3" / "aggregated" / "group_comparison.csv").to_string(index=False))
        return 0
    if gset == {"G1", "G2", "G3", "G2_G3", "G4", "G5"}:
        print(pd.read_csv(PROJECT_ROOT / "results" / "phase4" / "aggregated" / "paired_comparison.csv").to_string(index=False))
        return 0
    print(f"Unsupported group set: {args.groups}", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="Q-BlockOpt", description="Q-BlockOpt Research Framework CLI.")
    parser.add_argument("--version", action="version", version="Q-BlockOpt 0.4.0 (Phase 4)")
    sub = parser.add_subparsers(dest="command")

    ps = sub.add_parser("simulate", help="Run a single simulation (G1, G2, G3, G2_G3, G4, or G5).")
    ps.add_argument("--group", default="G1", choices=("G1", "G2", "G3", "G2_G3", "G4", "G5"))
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
    ps.add_argument("--nodes", type=int, default=20)
    ps.add_argument("--topology", default="small_world")
    ps.add_argument("--bandwidth", type=float, default=20.0)
    ps.add_argument("--fanout", type=int, default=3)
    ps.add_argument("--accounts", type=int, default=1000)
    ps.add_argument("--profile", choices=("uniform", "hotspot", "high_conflict", "invalid"), default="uniform")
    ps.set_defaults(func=_cmd_simulate)

    pb = sub.add_parser("benchmark", help="Run Phase 1–4 benchmarks.")
    pb.add_argument("--phase", type=int, default=4)
    pb.add_argument("--config", type=str, default=None)
    pb.add_argument("--quick", action="store_true")
    pb.add_argument("--pilot", action="store_true")
    pb.set_defaults(func=_cmd_benchmark)

    pa = sub.add_parser("analyse", help="Generate phase figures.")
    pa.add_argument("--phase", type=int, default=4)
    pa.set_defaults(func=_cmd_analyse)

    pv = sub.add_parser("validate", help="Validate phase outputs.")
    pv.add_argument("--phase", type=str, default="4")
    pv.set_defaults(func=_cmd_validate)

    ptc = sub.add_parser("train-classical", help="Train Phase 6B classical ML models (development only).")
    ptc.add_argument("--config", type=str, default=None)
    ptc.add_argument("--quick", action="store_true")
    ptc.set_defaults(func=_cmd_train_classical)

    pbc = sub.add_parser("benchmark-classical", help="Run Phase 6B/6C classical benchmarks.")
    pbc.add_argument("--development", action="store_true", default=True)
    pbc.add_argument("--matched-subsets", action="store_true")
    pbc.add_argument("--feature-ablation", action="store_true")
    pbc.add_argument("--robustness", action="store_true")
    pbc.set_defaults(func=_cmd_benchmark_classical)

    ptn = sub.add_parser("tune-classical", help="Run Phase 6C grouped hyperparameter tuning.")
    ptn.add_argument("--config", type=str, default="config/phase6c.yaml")
    ptn.set_defaults(func=_cmd_tune_classical)

    pc = sub.add_parser("compare", help="Print paired group comparisons.")
    pc.add_argument("--groups", nargs="+", required=True)
    pc.set_defaults(func=_cmd_compare)

    pd_cmd = sub.add_parser("dataset", help="Generate Phase 5 ML/QML datasets (no training).")
    pd_cmd.add_argument("--phase", type=int, default=5)
    pd_cmd.add_argument("--quick", action="store_true")
    pd_cmd.set_defaults(func=_cmd_dataset)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command is None:
        print("Q-BlockOpt Phase 4 ready. Run `--help` for commands.")
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
