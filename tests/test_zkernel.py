"""The Z-map fidelity kernel equals a classical product of one-qubit kernels (no PennyLane needed)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import qkernel


def test_z_kernel_is_classical_product():
    rng = np.random.default_rng(0)
    for n in (2, 4, 8, 10):
        X = rng.uniform(-2, 2, (9, n)); Y = rng.uniform(-2, 2, (5, n))
        K_sim = qkernel.quantum_kernel(X, Y, "z", 2)
        K_cf = qkernel.z_kernel_closed_form(X, Y)
        assert np.abs(K_sim - K_cf).max() < 1e-12


def test_zz_kernel_is_not_a_product():
    X = np.random.default_rng(1).uniform(-2, 2, (6, 4))
    assert np.abs(qkernel.quantum_kernel(X, None, "zz", 2) - qkernel.z_kernel_closed_form(X)).max() > 1e-3
