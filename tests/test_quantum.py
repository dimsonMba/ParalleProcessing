"""Correctness checks: fast simulators must reproduce PennyLane circuits. Run: pytest -q tests/"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np, pennylane as qml, torch
import qkernel
from models import VQC


def test_states_and_kernel_match_pennylane():
    rng = np.random.default_rng(0)
    for n in (4, 6, 8):
        for kind in ("z", "zz"):
            X = rng.uniform(-2, 2, (6, n))
            assert np.abs(qkernel.states_pennylane(X, kind) - qkernel.states_fast(X, kind)).max() < 1e-10
            K = qkernel.quantum_kernel(X, None, kind)
            Kp = np.array([[qkernel.pair_circuit_entry(a, b, kind) for b in X] for a in X])
            assert np.abs(K - Kp).max() < 1e-10


def test_vqc_matches_pennylane():
    n, L = 5, 2
    X = np.random.default_rng(1).normal(size=(7, n))
    m = VQC(n, layers=L, steps=3, seed=0, kind="zz").fit(X, np.array([0, 1, 0, 1, 0, 0, 1]))
    w = m.w.detach().numpy(); a, b = m.ab.detach().numpy()
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circ(x):
        qkernel.feature_map(x, n, "zz", 1)
        for l in range(L):
            for i in range(n):
                qml.RY(w[l, i, 0], wires=i); qml.RZ(w[l, i, 1], wires=i)
            for i in range(n):
                qml.CNOT(wires=[i, (i + 1) % n])
        return qml.expval(qml.PauliZ(0))
    ref = np.array([a * circ(m.scale * x) + b for x in X])
    assert np.abs(ref - m.decision_function(X)).max() < 1e-9


def test_chunked_kernel_matches_full():
    X = np.random.default_rng(2).uniform(-1, 1, (37, 6))
    Y = np.random.default_rng(3).uniform(-1, 1, (11, 6))
    S = qkernel.states_fast(X); T = qkernel.states_fast(Y)
    assert np.abs(qkernel.quantum_kernel(X, Y, chunk=5) - qkernel.gram_from_states(S, T)).max() < 1e-12


def test_projected_features_match_pennylane():
    n = 4
    X = np.random.default_rng(4).uniform(-2, 2, (5, n))
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circ(x):
        qkernel.feature_map(x, n, "zz", 2)
        return [qml.expval(P(q)) for q in range(n) for P in (qml.PauliX, qml.PauliY, qml.PauliZ)]
    ref = np.array([np.array(circ(x)) for x in X])
    assert np.abs(ref - qkernel.projected_features(X, "zz", 2)).max() < 1e-10


def test_reuploading_vqc_matches_pennylane():
    n, L = 4, 3
    X = np.random.default_rng(5).normal(size=(6, n))
    m = VQC(n, layers=L, steps=3, seed=0, kind="z", reupload=True).fit(X, np.array([0, 1, 0, 1, 1, 0]))
    w = m.w.detach().numpy(); a, b = m.ab.detach().numpy()
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circ(x):
        qkernel.feature_map(x, n, "z", 1)
        for l in range(L):
            if l > 0:
                for i in range(n):
                    qml.PhaseShift(2.0 * x[i], wires=i)
            for i in range(n):
                qml.RY(w[l, i, 0], wires=i); qml.RZ(w[l, i, 1], wires=i)
            for i in range(n):
                qml.CNOT(wires=[i, (i + 1) % n])
        return qml.expval(qml.PauliZ(0))
    ref = np.array([a * circ(m.scale * x) + b for x in X])
    assert np.abs(ref - m.decision_function(X)).max() < 1e-9
