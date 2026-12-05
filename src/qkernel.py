"""Quantum feature maps and fidelity-kernel Gram matrices, in four execution styles.

1. `pair_circuit_entry`  - hardware-faithful: one circuit U(x')^dagger U(x)|0>, read P(0..0), per
                           matrix entry (PennyLane). O(n^2) circuit evaluations; this is what the
                           MPI / thread / job-array layers distribute.
2. `states_pennylane`    - one statevector per sample (O(n) simulations, PennyLane broadcasting),
                           then K = |S_a S_b^dagger|^2.
3. `states_fast`         - same statevectors from a closed-form batched simulator (the Z/ZZ maps are
                           Hadamard layers interleaved with diagonal phases). NumPy on CPU, CuPy on
                           GPU via `xp`. Uses a fast Walsh-Hadamard transform, O(n 2^n) per sample.
4. `gram_from_states`    - BLAS (threaded) overlap; the n^2 part once states are cached.

Feature maps follow Qiskit's ZFeatureMap / ZZFeatureMap (linear entanglement):
    per repetition: H on every qubit; P(2 x_i) on qubit i; for neighbours (i,i+1):
    CX . P(2 (pi - x_i)(pi - x_j)) . CX
"""
from __future__ import annotations

import functools

import numpy as np


# ----------------------------------------------------------------------------- PennyLane reference
def feature_map(x, n_qubits: int, kind: str = "zz", reps: int = 2):
    import pennylane as qml
    for _ in range(reps):
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
            qml.PhaseShift(2.0 * x[..., i], wires=i)
        if kind == "zz":
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
                qml.PhaseShift(2.0 * (np.pi - x[..., i]) * (np.pi - x[..., i + 1]), wires=i + 1)
                qml.CNOT(wires=[i, i + 1])


@functools.lru_cache(maxsize=None)
def _pair_qnode(n_qubits: int, kind: str, reps: int, device: str):
    import pennylane as qml
    dev = qml.device(device, wires=n_qubits)

    @qml.qnode(dev)
    def circ(x1, x2):
        feature_map(x1, n_qubits, kind, reps)
        qml.adjoint(feature_map)(x2, n_qubits, kind, reps)
        return qml.probs(wires=range(n_qubits))
    return circ


def pair_circuit_entry(x1, x2, kind="zz", reps=2, device="lightning.qubit") -> float:
    """k(x1,x2) = |<phi(x2)|phi(x1)>|^2 from a single overlap circuit."""
    return float(_pair_qnode(len(x1), kind, reps, device)(x1, x2)[0])


def pair_circuit_rows(XA, XB, rows, kind="zz", reps=2, device="lightning.qubit", symmetric=False):
    """Rows `rows` of the Gram matrix by one circuit per entry (unit of distributed work)."""
    out = np.zeros((len(rows), len(XB)))
    for a, i in enumerate(rows):
        j0 = i if symmetric else 0                      # upper triangle only when K is symmetric
        for j in range(j0, len(XB)):
            out[a, j] = pair_circuit_entry(XA[i], XB[j], kind, reps, device)
    return out


def states_pennylane(X, kind="zz", reps=2, device="default.qubit") -> np.ndarray:
    import pennylane as qml
    n = X.shape[1]
    dev = qml.device(device, wires=n)

    @qml.qnode(dev)
    def circ(x):
        feature_map(x, n, kind, reps)
        return qml.state()
    if device == "default.qubit":
        return np.asarray(circ(X))                       # parameter broadcasting: one batched call
    return np.stack([np.asarray(circ(x)) for x in X])


# --------------------------------------------------------------------------- closed-form simulator
@functools.lru_cache(maxsize=None)
def _tables(n: int):
    k = np.arange(2 ** n)
    bits = ((k[:, None] >> (n - 1 - np.arange(n))) & 1).astype(np.float64)   # wire 0 = MSB (PennyLane)
    xor = np.abs(bits[:, :-1] - bits[:, 1:])                                  # b_i XOR b_{i+1}
    return bits, xor


def _hadamard_all(psi, n, xp):
    """Apply H to every qubit: fast Walsh-Hadamard transform over the last axis."""
    B = psi.shape[0]
    for i in range(n):
        v = psi.reshape(B, 2 ** i, 2, 2 ** (n - i - 1))
        a, b = v[:, :, 0, :], v[:, :, 1, :]
        psi = xp.stack([a + b, a - b], axis=2).reshape(B, -1) / np.sqrt(2.0)
    return psi


def states_fast(X, kind="zz", reps=2, xp=np, dtype=None):
    """Batched statevectors, shape (len(X), 2^n). `xp` may be numpy or cupy; dtype complex128 (default) or complex64."""
    dtype = dtype or xp.complex128
    X = xp.asarray(X, dtype=xp.float64)
    n = X.shape[1]
    bits, xor = (xp.asarray(t) for t in _tables(n))
    phase = 2.0 * X @ bits.T
    if kind == "zz":
        phase = phase + (2.0 * (np.pi - X[:, :-1]) * (np.pi - X[:, 1:])) @ xor.T
    diag = xp.exp(1j * phase).astype(dtype)
    psi = xp.zeros((X.shape[0], 2 ** n), dtype=dtype)
    psi[:, 0] = 1.0
    for _ in range(reps):
        psi = _hadamard_all(psi, n, xp) * diag
    return psi


def gram_from_states(SA, SB=None, xp=np):
    SB = SA if SB is None else SB
    return xp.abs(SA @ SB.conj().T) ** 2


def quantum_kernel(XA, XB=None, kind="zz", reps=2, xp=np, chunk=1024):
    """Fidelity kernel. Rows of XA are processed in chunks so 12-16 qubit kernels fit in memory;
    complex64 is used above 12 qubits."""
    n = XA.shape[1]
    dt = xp.complex64 if n > 12 else xp.complex128
    SB = states_fast(XB if XB is not None else XA, kind, reps, xp, dt)
    out = np.empty((len(XA), SB.shape[0]))
    for i in range(0, len(XA), chunk):
        SA = states_fast(XA[i:i + chunk], kind, reps, xp, dt)
        K = gram_from_states(SA, SB, xp)
        out[i:i + chunk] = K if xp is np else xp.asnumpy(K)
    return out


def z_kernel_closed_form(XA, XB=None):
    """The Z feature map (reps=2) has no entangling gate, so its fidelity kernel is a product of
    one-qubit kernels and needs no quantum simulation:
        k(x, y) = prod_i [cos^2 x_i cos^2 y_i + sin^2 x_i sin^2 y_i
                          + 2 cos x_i cos y_i sin x_i sin y_i cos(2(x_i - y_i))]
    O(n) per entry instead of O(2^n). Used as the classical twin of QSVM-Z (tests/test_zkernel.py)."""
    XB = XA if XB is None else XB
    a, b = XA[:, None, :], XB[None, :, :]
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    k1 = ca**2 * cb**2 + sa**2 * sb**2 + 2 * ca * cb * sa * sb * np.cos(2 * (a - b))
    return k1.prod(-1)


def projected_features(X, kind="zz", reps=2, xp=np):
    """Projected quantum kernel features (Huang et al. 2021): for every qubit, the expectation values
    <X>, <Y>, <Z> of its one-qubit reduced state. Returns (len(X), 3n) real features; an RBF kernel on
    them is the projected quantum kernel, which avoids the exponential concentration of fidelity kernels."""
    n = X.shape[1]
    psi = states_fast(X, kind, reps, xp)
    B = psi.shape[0]
    feats = []
    for q in range(n):
        v = psi.reshape(B, 2 ** q, 2, 2 ** (n - q - 1))
        a, b = v[:, :, 0, :], v[:, :, 1, :]
        ab = (a.conj() * b).sum(axis=(1, 2))
        feats += [2 * ab.real, 2 * ab.imag, (abs(a) ** 2).sum(axis=(1, 2)) - (abs(b) ** 2).sum(axis=(1, 2))]
    F = xp.stack(feats, axis=1)
    return F if xp is np else xp.asnumpy(F)


# ------------------------------------------------------------------ Phase 2: regional / left-right
def zone_kernels(XA, XB=None, kind="zz", reps=2, xp=np):
    """One small fidelity kernel per lung zone. XA: (nA, Z, q) zone features (q qubits per zone).
    Returns (Z, nA, nB): K[j] = |<phi(xb_j)|phi(xa_j)>|^2 on zone j's q-qubit circuit."""
    XB = XA if XB is None else XB
    return np.stack([quantum_kernel(XA[:, j, :], XB[:, j, :], kind, reps, xp) for j in range(XA.shape[1])])


def rbf_zone_kernels(XA, XB=None, gamma=1.0):
    """Classical control for zone_kernels: one RBF kernel exp(-gamma ||a_j - b_j||^2) per zone."""
    XB = XA if XB is None else XB
    out = np.empty((XA.shape[1], len(XA), len(XB)))
    for j in range(XA.shape[1]):                     # ||a||^2 + ||b||^2 - 2ab per zone: O(nA nB) memory
        A, B = XA[:, j, :], XB[:, j, :]
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * A @ B.T
        out[j] = np.exp(-gamma * np.maximum(d2, 0.0))
    return out


def combine_zone_kernels(Ks, rule="sum"):
    """sum: mean of the zone kernels (diagonal stays 1). prod: product, i.e. the fidelity kernel of the
    product state over all Z*q qubits with no entangling gate between zones (for RBF: one RBF on the
    concatenated zones)."""
    if rule == "sum":
        return Ks.mean(0)
    if rule == "prod":
        return Ks.prod(0)
    raise ValueError(rule)


def lr_symmetry_quantum(X, kind="zz", reps=2, xp=np):
    """Left-right symmetry score of each image: fidelity |<phi(R)|phi(L)>|^2 between the states that
    encode the left and right halves of the SAME image. X: (n, 2, q) with a PCA shared by both sides."""
    SL = states_fast(X[:, 0, :], kind, reps, xp)
    SR = states_fast(X[:, 1, :], kind, reps, xp)
    s = xp.abs((SL * SR.conj()).sum(1)) ** 2
    return s if xp is np else xp.asnumpy(s)


def lr_standard_quantum(XA, XB=None, kind="zz", reps=2, xp=np):
    """Standard fidelity kernel on the two halves: k(L,L') k(R,R') = fidelity of phi(L) (x) phi(R)."""
    return combine_zone_kernels(zone_kernels(XA, XB, kind, reps, xp), "prod")
