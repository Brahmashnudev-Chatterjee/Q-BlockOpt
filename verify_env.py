"""Phase 0 environment and subsystem verification script for Q-BlockOpt.

Tests:
1. Python runtime version and 64-bit architecture.
2. Imports and versions of all required packages.
3. PennyLane six-qubit variational circuit execution (local CPU simulator).
4. Qiskit Aer quantum circuit simulation (local CPU simulator).
5. PyTorch CPU tensor operations and autograd gradient check.
6. SimPy discrete-event queuing simulation.
7. NetworkX transaction dependency DAG and topological stage scheduling.
8. Windows-safe multiprocessing execution with top-level picklable worker.

Results are printed to stdout and saved as JSON to
``results/phase0/env_verification.json``.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import platform
import struct
import sys
import time
from typing import Any

SEED = 42

REQUIRED_IMPORTS: list[tuple[str, str]] = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("networkx", "networkx"),
    ("simpy", "simpy"),
    ("pennylane", "pennylane"),
    ("qiskit", "qiskit"),
    ("qiskit-aer", "qiskit_aer"),
    ("torch", "torch"),
    ("streamlit", "streamlit"),
    ("plotly", "plotly"),
    ("pytest", "pytest"),
    ("pytest-cov", "pytest_cov"),
    ("jupyterlab", "jupyterlab"),
    ("sqlalchemy", "sqlalchemy"),
    ("pyyaml", "yaml"),
]


def _square_worker(value: int) -> int:
    """Top-level picklable worker required for Windows multiprocessing spawn."""
    return value * value


def check_python_runtime() -> dict[str, Any]:
    """Verify Python 3.11 64-bit runtime."""
    version_info = sys.version_info
    bits = struct.calcsize("P") * 8
    passed = version_info.major == 3 and version_info.minor == 11 and bits == 64
    return {
        "passed": passed,
        "python_version": platform.python_version(),
        "executable": sys.executable,
        "architecture_bits": bits,
        "platform": platform.platform(),
    }


def check_dependencies() -> dict[str, Any]:
    """Import every required dependency and record installed version."""
    versions: dict[str, str] = {}
    errors: dict[str, str] = {}
    for display_name, module_name in REQUIRED_IMPORTS:
        try:
            module = importlib.import_module(module_name)
            versions[display_name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:  # pragma: no cover - defensive reporting
            errors[display_name] = f"{type(exc).__name__}: {exc}"
    return {
        "passed": len(errors) == 0,
        "count": len(versions),
        "versions": versions,
        "errors": errors,
    }


def check_pennylane_vqc() -> dict[str, Any]:
    """Execute the illustrative 6-qubit PennyLane circuit on default.qubit."""
    import numpy as np
    import pennylane as qml

    n_qubits = 6
    n_layers = 3
    rng = np.random.default_rng(SEED)
    weights = rng.uniform(-np.pi, np.pi, size=(n_layers, n_qubits, 3))
    sample = np.array([0.2, 0.5, 0.7, 0.3, 0.8, 0.4], dtype=float)

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def quantum_circuit(inputs: np.ndarray, circuit_weights: np.ndarray):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(circuit_weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    t0 = time.perf_counter()
    output = np.asarray(quantum_circuit(sample, weights), dtype=float)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    passed = (
        output.shape == (n_qubits,)
        and bool(np.all(np.isfinite(output)))
        and bool(np.all((output >= -1.0001) & (output <= 1.0001)))
    )
    return {
        "passed": passed,
        "device": "default.qubit",
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "sample_inputs": sample.tolist(),
        "expectation_values": [round(float(x), 6) for x in output],
        "elapsed_ms": round(elapsed_ms, 3),
    }


def check_qiskit_aer() -> dict[str, Any]:
    """Simulate a 6-qubit angle-encoded entangling circuit on Qiskit Aer."""
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator

    n_qubits = 6
    shots = 1024
    angles = [0.2, 0.5, 0.7, 0.3, 0.8, 0.4]

    qc = QuantumCircuit(n_qubits, n_qubits)
    for i, theta in enumerate(angles):
        qc.ry(theta, i)
    for i in range(n_qubits - 1):
        qc.cx(i, i + 1)
    qc.measure(range(n_qubits), range(n_qubits))

    simulator = AerSimulator(seed_simulator=SEED)
    compiled = transpile(qc, simulator, seed_transpiler=SEED)

    t0 = time.perf_counter()
    result = simulator.run(compiled, shots=shots, seed_simulator=SEED).result()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    counts = result.get_counts()
    total_shots = sum(counts.values())
    top_counts = dict(
        sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
    )

    return {
        "passed": total_shots == shots,
        "simulator": "AerSimulator",
        "n_qubits": n_qubits,
        "circuit_depth": int(compiled.depth()),
        "shots": shots,
        "total_shots_returned": total_shots,
        "unique_bitstrings": len(counts),
        "top_5_counts": top_counts,
        "elapsed_ms": round(elapsed_ms, 3),
    }


def check_pytorch_cpu() -> dict[str, Any]:
    """Run CPU tensor multiplication and autograd check in PyTorch."""
    import torch

    torch.manual_seed(SEED)
    x = torch.randn(4, 6, requires_grad=True)
    w = torch.randn(6, 3, requires_grad=True)
    logits = x @ w
    targets = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    y = torch.softmax(logits, dim=1)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()

    grad_norm = float(w.grad.norm().item()) if w.grad is not None else 0.0
    passed = (
        y.shape == (4, 3)
        and w.grad is not None
        and bool(torch.isfinite(w.grad).all().item())
        and grad_norm > 0.0
    )
    return {
        "passed": passed,
        "device": str(x.device),
        "cuda_available": bool(torch.cuda.is_available()),
        "output_shape": list(y.shape),
        "loss": round(float(loss.item()), 6),
        "grad_norm": round(grad_norm, 6),
        "num_threads": int(torch.get_num_threads()),
    }


def check_simpy() -> dict[str, Any]:
    """Run a minimal deterministic SimPy discrete-event simulation."""
    import simpy

    processed: list[tuple[str, float]] = []

    def tx_process(env: simpy.Environment, tx_id: str, delay: float) -> Any:
        yield env.timeout(delay)
        processed.append((tx_id, float(env.now)))

    env = simpy.Environment()
    for idx in range(5):
        env.process(tx_process(env, f"T{idx + 1}", delay=0.5 * (idx + 1)))
    env.run()

    passed = len(processed) == 5 and processed[-1][1] == 2.5
    return {
        "passed": passed,
        "events_processed": len(processed),
        "final_sim_time": float(env.now),
        "events": processed,
    }


def check_networkx_dag() -> dict[str, Any]:
    """Verify transaction dependency DAG construction and stage scheduling."""
    import networkx as nx

    dag = nx.DiGraph()
    dag.add_nodes_from(["T1", "T2", "T3", "T4", "T5"])
    # Matches the Q-BlockOpt dependency graph diagram:
    # T1 (A->B) and T2 (C->D) precede T4 (B->C); T3 (E->F) precedes T5 (F->G).
    dag.add_edges_from([("T1", "T4"), ("T2", "T4"), ("T3", "T5")])

    is_dag = nx.is_directed_acyclic_graph(dag)
    stages = [sorted(gen) for gen in nx.topological_generations(dag)]
    passed = is_dag and stages == [["T1", "T2", "T3"], ["T4", "T5"]]
    return {
        "passed": passed,
        "is_dag": is_dag,
        "execution_stages": stages,
    }


def check_multiprocessing() -> dict[str, Any]:
    """Verify Windows-safe spawn multiprocessing with ProcessPoolExecutor."""
    inputs = [1, 2, 3, 4, 5, 6]
    expected = [x * x for x in inputs]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(_square_worker, inputs))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "passed": results == expected,
        "inputs": inputs,
        "results": results,
        "elapsed_ms": round(elapsed_ms, 3),
    }


def main() -> int:
    """Execute all Phase 0 verification checks and persist JSON report."""
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "checks": {},
    }

    checks = [
        ("python_runtime", check_python_runtime),
        ("dependencies", check_dependencies),
        ("pennylane_vqc", check_pennylane_vqc),
        ("qiskit_aer", check_qiskit_aer),
        ("pytorch_cpu", check_pytorch_cpu),
        ("simpy", check_simpy),
        ("networkx_dag", check_networkx_dag),
        ("multiprocessing", check_multiprocessing),
    ]

    all_passed = True
    for name, fn in checks:
        print(f"=== Check: {name} ===")
        try:
            result = fn()
        except Exception as exc:  # pragma: no cover - defensive reporting
            result = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        report["checks"][name] = result
        status = "PASS" if result.get("passed") else "FAIL"
        all_passed = all_passed and bool(result.get("passed"))
        print(f"Status: {status}")
        print(json.dumps(result, indent=2))
        print()

    report["overall_passed"] = all_passed

    out_dir = Path(__file__).resolve().parent / "results" / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "env_verification.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Verification report saved to: {out_path}")
    print(f"OVERALL RESULT: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
