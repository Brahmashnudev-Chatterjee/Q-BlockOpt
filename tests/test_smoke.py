"""Automated Phase 0 smoke tests for the Q-BlockOpt environment and layout."""

from __future__ import annotations

from pathlib import Path
import struct
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_python_version_311_64bit() -> None:
    """Ensure tests run inside Python 3.11 64-bit."""
    assert sys.version_info.major == 3
    assert sys.version_info.minor == 11
    assert struct.calcsize("P") * 8 == 64


def test_project_directory_structure() -> None:
    """Ensure all required Q-BlockOpt packages and folders exist."""
    expected_dirs = [
        "datasets/raw",
        "datasets/processed",
        "datasets/simulation",
        "blockchain",
        "layer2",
        "parallel",
        "network",
        "classical_ml",
        "quantum_ml",
        "optimisation",
        "experiments",
        "results",
        "tests",
    ]
    for rel in expected_dirs:
        assert (PROJECT_ROOT / rel).is_dir(), f"Missing directory: {rel}"


def test_required_root_files_exist() -> None:
    """Ensure key root-level files exist."""
    for filename in ("main.py", "dashboard.py", "verify_env.py", "README.md", ".gitignore"):
        assert (PROJECT_ROOT / filename).is_file(), f"Missing file: {filename}"


def test_all_packages_importable() -> None:
    """Ensure every local package and core dependency imports cleanly."""
    import importlib

    for pkg in (
        "blockchain",
        "layer2",
        "parallel",
        "network",
        "classical_ml",
        "quantum_ml",
        "optimisation",
        "experiments",
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "matplotlib",
        "seaborn",
        "networkx",
        "simpy",
        "pennylane",
        "qiskit",
        "qiskit_aer",
        "torch",
        "streamlit",
        "plotly",
        "pytest",
        "pytest_cov",
        "jupyterlab",
        "sqlalchemy",
        "yaml",
    ):
        assert importlib.import_module(pkg) is not None


def test_pennylane_six_qubit_circuit() -> None:
    """Smoke-test the six-qubit PennyLane variational circuit on CPU."""
    import numpy as np
    import pennylane as qml

    n_qubits = 6
    n_layers = 3
    rng = np.random.default_rng(42)
    weights = rng.uniform(-np.pi, np.pi, size=(n_layers, n_qubits, 3))
    sample = np.array([0.2, 0.5, 0.7, 0.3, 0.8, 0.4])

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(inputs: np.ndarray, params: np.ndarray):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(params, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    out = np.asarray(circuit(sample, weights), dtype=float)
    assert out.shape == (6,)
    assert np.all(np.isfinite(out))
    assert np.all((out >= -1.0001) & (out <= 1.0001))


def test_qiskit_aer_simulation() -> None:
    """Smoke-test a six-qubit circuit on Qiskit AerSimulator."""
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator

    qc = QuantumCircuit(6, 6)
    for i, angle in enumerate([0.2, 0.5, 0.7, 0.3, 0.8, 0.4]):
        qc.ry(angle, i)
    for i in range(5):
        qc.cx(i, i + 1)
    qc.measure(range(6), range(6))

    sim = AerSimulator(seed_simulator=42)
    compiled = transpile(qc, sim, seed_transpiler=42)
    counts = sim.run(compiled, shots=256, seed_simulator=42).result().get_counts()
    assert sum(counts.values()) == 256


def test_pytorch_autograd_cpu() -> None:
    """Smoke-test PyTorch CPU tensor computation and backpropagation."""
    import torch

    torch.manual_seed(42)
    x = torch.randn(2, 6)
    w = torch.randn(6, 3, requires_grad=True)
    logits = x @ w
    targets = torch.tensor([0, 2], dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()
    assert w.grad is not None
    assert torch.isfinite(w.grad).all().item()
    assert float(w.grad.norm().item()) > 0.0


def test_simpy_discrete_event_simulation() -> None:
    """Smoke-test deterministic SimPy event execution."""
    import simpy

    timestamps: list[float] = []

    def worker(env: simpy.Environment, delay: float):
        yield env.timeout(delay)
        timestamps.append(float(env.now))

    env = simpy.Environment()
    for d in (0.5, 1.0, 1.5):
        env.process(worker(env, d))
    env.run()
    assert timestamps == [0.5, 1.0, 1.5]


def test_networkx_dependency_dag() -> None:
    """Smoke-test NetworkX topological execution stages."""
    import networkx as nx

    g = nx.DiGraph()
    g.add_nodes_from(["T1", "T2", "T3", "T4", "T5"])
    g.add_edges_from([("T1", "T4"), ("T2", "T4"), ("T3", "T5")])
    assert nx.is_directed_acyclic_graph(g)
    stages = [sorted(s) for s in nx.topological_generations(g)]
    assert stages == [["T1", "T2", "T3"], ["T4", "T5"]]


def test_windows_multiprocessing() -> None:
    """Smoke-test multiprocessing spawn safety on Windows."""
    from verify_env import _square_worker
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(_square_worker, [1, 2, 3, 4])) == [1, 4, 9, 16]


def test_main_cli_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    """Ensure main.py entry point runs without error."""
    from main import main

    exit_code = main([])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Q-BlockOpt" in captured.out
