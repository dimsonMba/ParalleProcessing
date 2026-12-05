"""Classical baselines, quantum-kernel SVM, variational quantum classifier and deep-learning
references, under one protocol.

Feature-based models (classical + quantum) are tuned, calibrated and thresholded on the TRAINING
sample only:
  1. hyper-parameters by 3-fold stratified CV on average precision,
  2. out-of-fold scores -> Platt scaling -> prior-shift to deployment prevalence -> F1-optimal threshold,
  3. refit on the full training sample, score the fixed test set once.
The end-to-end CNN uses a stratified 20% hold-out of the same training sample for early stopping,
calibration and threshold (re-training 3x per fold would be too costly on CPU).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

import qkernel
from common import all_metrics

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def _cv(seed):
    return StratifiedKFold(3, shuffle=True, random_state=seed)


def _prior_shift(p, pi_s, pi_t):
    """Re-express probabilities learned at training prevalence pi_s for deployment prevalence pi_t."""
    lo = np.log(np.clip(p, 1e-12, 1 - 1e-12) / np.clip(1 - p, 1e-12, 1)) + np.log(pi_t / (1 - pi_t)) - np.log(pi_s / (1 - pi_s))
    return 1.0 / (1.0 + np.exp(-lo))


def _calibrator(oof, y, pi_t):
    """Platt scaling on held-out scores, prior-shift correction to the deployment prevalence, and an
    F1-optimal threshold found on the held-out sample re-weighted to that prevalence."""
    pi_s = y.mean()
    platt = LogisticRegression(C=1e3).fit(oof.reshape(-1, 1), y)
    to_prob = lambda s: _prior_shift(platt.predict_proba(np.asarray(s).reshape(-1, 1))[:, 1], pi_s, pi_t)
    p = to_prob(oof)
    w = np.where(y == 1, 1.0, (1 - pi_t) / pi_t * pi_s / (1 - pi_s))
    pr, rc, th = precision_recall_curve(y, p, sample_weight=w)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return to_prob, float(th[int(np.argmax(f1))])


def _finish(name, y_te, s_te, oof, y_tr, t_fit, pi_t, extra=None):
    to_prob, thr = _calibrator(oof, y_tr, pi_t)
    out = dict(model=name, t_fit=t_fit, **all_metrics(y_te, s_te, to_prob(s_te), thr), **(extra or {}))
    out["_scores"] = np.asarray(s_te, dtype=np.float32)       # popped by sweep.py and saved per task
    return out


def _score(est, X):
    return est.decision_function(X) if hasattr(est, "decision_function") else est.predict_proba(X)[:, 1]


def run_sklearn(name, est, grid, Xtr, ytr, Xte, yte, seed, pi_t, n_jobs=1):
    t0 = time.perf_counter()
    gs = GridSearchCV(est, grid, scoring="average_precision", cv=_cv(seed), n_jobs=n_jobs, refit=True).fit(Xtr, ytr)
    method = "decision_function" if hasattr(est, "decision_function") else "predict_proba"
    oof = cross_val_predict(gs.best_estimator_, Xtr, ytr, cv=_cv(seed + 1), method=method, n_jobs=n_jobs)
    oof = oof[:, 1] if oof.ndim == 2 else oof
    s_te = _score(gs.best_estimator_, Xte)
    return _finish(name, yte, s_te, oof, ytr, time.perf_counter() - t0, pi_t, dict(params=str(gs.best_params_)))


# Tuning grids. "v1" reproduces the Phase 1 Babbage run (job 91907). In that run the selected value sat on
# a grid edge in 46-73% of fits (QSVM scale, RBF gamma, logistic-regression C), so "v2" widens every grid
# and gives each tuned feature model the same number of settings (18). VQC is the exception: each
# setting costs a full circuit training, so it gets 4 input scales (it had none before).
# "v3" widens the two grids that v2 runs still hit at an edge: the C grid shared by every kernel SVM
# (quantum and RBF alike; v2 fits chose C=10 for QSVM-ZZ up to 57% of the time and C=0.1 for the RBF-SVM up
# to 52%) goes from 3 to 9 values over 0.01..100, and the VQC input scale gains 0.01 and 0.02 (VQC-ZZ chose
# 0.05, the smallest v2 scale, in 53-61% of fits). Every other grid is as in v2.
GRID = "v2"


def set_grid(name: str):
    global GRID
    assert name in ("v1", "v2", "v3"), name
    GRID = name


def n_settings(model: str, d: int = 8) -> int:
    """Number of hyper-parameter settings a model is tuned over (reported in the paper)."""
    if model.startswith("qsvm"):
        return len(qsvm_scales()) * len(svm_C())
    if model.startswith("vqc"):
        return len(vqc_scales(model.split("_")[-1]))
    if model.startswith("pqk"):
        return len(PQK_SCALES) * 9
    if model.startswith(("rqk_", "lrq_")):                  # Phase 2 quantum designs: scale x C, like QSVM
        return len(qsvm_scales()) * len(svm_C())
    if model.startswith(("rrbf_", "lrc_")):                 # their classical controls: gamma x C
        return len(rbf_gammas(1)) * len(svm_C())
    est, grid = classical_models(d, 0)[model]
    n = 1
    for v in grid.values():
        n *= len(v)
    return n


def classical_models(d, seed):
    if GRID == "v1":
        return {
            "logreg": (LogisticRegression(class_weight="balanced", max_iter=2000), {"C": [0.01, 0.1, 1, 10]}),
            "svm_rbf": (SVC(kernel="rbf", class_weight="balanced"),
                        {"C": [0.1, 1, 10], "gamma": [0.3 / d, 1.0 / d, 3.0 / d]}),
            "mlp": (MLPClassifier(max_iter=300, random_state=seed),
                    {"hidden_layer_sizes": [(16,), (32, 16)], "alpha": [1e-4, 1e-2]}),
        }
    return {
        "logreg": (LogisticRegression(class_weight="balanced", max_iter=5000), {"C": list(np.logspace(-5, 3, 18))}),
        "svm_rbf": (SVC(kernel="rbf", class_weight="balanced"),
                    {"C": svm_C(), "gamma": [g / d for g in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)]}),
        "mlp": (MLPClassifier(max_iter=300, random_state=seed),
                {"hidden_layer_sizes": [(16,), (32, 16), (64,)], "alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]}),
    }


# ------------------------------------------------------------------------------------- QSVM
QSVM_C = [0.1, 1, 10]                  # v1/v2 C grid of every kernel SVM; use svm_C() for the active grid


def svm_C():
    return [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100] if GRID == "v3" else QSVM_C


def qsvm_scales():
    """Feature-map bandwidth: x = scale * standardized PC. v2 extends the grid downwards, where the
    Phase 1 fits piled up and where Shaydulin & Wild (2022) locate the useful fidelity-kernel regime."""
    return [0.1, 0.25, 0.5, 1.0] if GRID == "v1" else [0.01, 0.02, 0.05, 0.1, 0.25, 0.5]


def run_qsvm(kind, Xtr, ytr, Xte, yte, seed, pi_t, xp=np):
    """Fidelity-kernel SVM. Bandwidth and C tuned by CV on precomputed Gram matrices."""
    t0 = time.perf_counter(); t_k = 0.0; best = None
    for sc in qsvm_scales():
        tk = time.perf_counter(); K = qkernel.quantum_kernel(sc * Xtr, None, kind, 2, xp); t_k += time.perf_counter() - tk
        gs = GridSearchCV(SVC(kernel="precomputed", class_weight="balanced"), {"C": svm_C()},
                          scoring="average_precision", cv=_cv(seed), refit=True).fit(K, ytr)
        if best is None or gs.best_score_ > best[0]:
            best = (gs.best_score_, sc, gs.best_estimator_, K)
    _, sc, est, K = best
    oof = cross_val_predict(est, K, ytr, cv=_cv(seed + 1), method="decision_function")
    tk = time.perf_counter(); Kte = qkernel.quantum_kernel(sc * Xte, sc * Xtr, kind, 2, xp); t_k += time.perf_counter() - tk
    s_te = est.decision_function(Kte)
    off = K[~np.eye(len(K), dtype=bool)]
    return _finish(f"qsvm_{kind}", yte, s_te, oof, ytr, time.perf_counter() - t0, pi_t,
                   dict(t_kernel=t_k, params=f"scale={sc},C={est.C}", k_offdiag_mean=float(off.mean())))


# ------------------------------------------------- Phase 2: regional and left-right kernels
# Every quantum design below has a classical control built from the SAME inputs and the SAME combination
# rule, tuned over the same number of settings (len(qsvm_scales()) bandwidths x QSVM_C; see n_settings),
# so a quantum win cannot come from better inputs or a bigger search.
SYM_WEIGHT = 0.5        # left-right designs: K = (1 - w) K_standard + w K_symmetry, fixed (not tuned)


def rbf_gammas(dim):
    """RBF bandwidths for the controls: as many as qsvm_scales(), on the svm_rbf v2 ladder, per input dim."""
    g = (0.1, 0.3, 1.0, 3.0) if GRID == "v1" else (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
    assert len(g) == len(qsvm_scales())
    return [x / dim for x in g]


def _tune_precomputed(name, gram, params, label, Xtr, ytr, Xte, yte, seed, pi_t, extra=None):
    """Same protocol as run_qsvm for any Gram function gram(p, A, B) (B=None: train x train): bandwidth p
    and C by 3-fold CV on average precision, out-of-fold scores of the winner for calibration."""
    t0 = time.perf_counter(); t_k = 0.0; best = None
    for p in params:
        tk = time.perf_counter(); K = gram(p, Xtr, None); t_k += time.perf_counter() - tk
        gs = GridSearchCV(SVC(kernel="precomputed", class_weight="balanced"), {"C": svm_C()},
                          scoring="average_precision", cv=_cv(seed), refit=True).fit(K, ytr)
        if best is None or gs.best_score_ > best[0]:
            best = (gs.best_score_, p, gs.best_estimator_, K)
    _, p, est, K = best
    oof = cross_val_predict(est, K, ytr, cv=_cv(seed + 1), method="decision_function")
    tk = time.perf_counter(); Kte = gram(p, Xte, Xtr); t_k += time.perf_counter() - tk
    s_te = est.decision_function(Kte)
    off = K[~np.eye(len(K), dtype=bool)]
    ex = dict(t_kernel=t_k, params=f"{label}={p:.4g},C={est.C}", k_offdiag_mean=float(off.mean()),
              k_offdiag_std=float(off.std()))
    ex.update(extra(p) if callable(extra) else (extra or {}))
    return _finish(name, yte, s_te, oof, ytr, time.perf_counter() - t0, pi_t, ex)


def run_regional_qsvm(kind, rule, Xtr, ytr, Xte, yte, seed, pi_t, xp=np):
    """Design 1. X: (n, 6, q) per-zone PCA features. One q-qubit fidelity kernel per lung zone,
    combined by `rule` (sum = mean, prod = product)."""
    gram = lambda sc, A, B: qkernel.combine_zone_kernels(
        qkernel.zone_kernels(sc * A, None if B is None else sc * B, kind, 2, xp), rule)
    return _tune_precomputed(f"rqk_{kind}_{rule}", gram, qsvm_scales(), "scale", Xtr, ytr, Xte, yte, seed, pi_t)


def run_regional_rbf(rule, Xtr, ytr, Xte, yte, seed, pi_t):
    """Control for design 1: one RBF kernel per zone on the same zone features, same rule and budget."""
    gram = lambda g, A, B: qkernel.combine_zone_kernels(qkernel.rbf_zone_kernels(A, B, g), rule)
    return _tune_precomputed(f"rrbf_{rule}", gram, rbf_gammas(Xtr.shape[2]), "gamma", Xtr, ytr, Xte, yte, seed, pi_t)


def _lr_gram(std, sym):
    """K = (1-w) std(p, A, B) + w exp(-(s_a - s_b)^2 / 2 sigma^2), s = per-image symmetry score sym(p, X).
    sigma = std of the training scores (B is the training set whenever it is given)."""
    def gram(p, A, B):
        sA = sym(p, A); sB = sA if B is None else sym(p, B)
        sig = max(float(sB.std()), 1e-6)
        Ks = np.exp(-(sA[:, None] - sB[None, :]) ** 2 / (2 * sig ** 2))
        return (1 - SYM_WEIGHT) * std(p, A, B) + SYM_WEIGHT * Ks
    return gram


def _sym_extra(sym, Xtr, ytr):
    """Diagnostic: training-sample AP of the symmetry score alone (low left-right similarity = finding)."""
    return lambda p: dict(sym_auprc_train=float(average_precision_score(ytr, -sym(p, Xtr))))


def run_lr_qsvm(kind, Xtr, ytr, Xte, yte, seed, pi_t, xp=np):
    """Design 2. X: (n, 2, q) left/right half features with one shared PCA. Symmetry score = fidelity
    between the left-half and right-half states of the same image; standard kernel = k(L,L') k(R,R')."""
    std = lambda sc, A, B: qkernel.lr_standard_quantum(sc * A, None if B is None else sc * B, kind, 2, xp)
    sym = lambda sc, X: qkernel.lr_symmetry_quantum(sc * X, kind, 2, xp)
    return _tune_precomputed(f"lrq_{kind}", _lr_gram(std, sym), qsvm_scales(), "scale", Xtr, ytr, Xte, yte, seed,
                             pi_t, _sym_extra(sym, Xtr, ytr))


def run_lr_classical(sim, Xtr, ytr, Xte, yte, seed, pi_t):
    """Control for design 2 on the same halves: standard kernel = RBF on [L, R]; symmetry score =
    RBF similarity exp(-gamma ||L - R||^2) (sim="rbf") or cosine similarity of L and R (sim="cos")."""
    std = lambda g, A, B: qkernel.combine_zone_kernels(qkernel.rbf_zone_kernels(A, B, g), "prod")
    if sim == "rbf":
        sym = lambda g, X: np.exp(-g * ((X[:, 0] - X[:, 1]) ** 2).sum(1))
    elif sim == "cos":
        sym = lambda g, X: (X[:, 0] * X[:, 1]).sum(1) / (np.linalg.norm(X[:, 0], axis=1) * np.linalg.norm(X[:, 1], axis=1) + 1e-12)
    else:
        raise ValueError(sim)
    return _tune_precomputed(f"lrc_{sim}", _lr_gram(std, sym), rbf_gammas(2 * Xtr.shape[2]), "gamma", Xtr, ytr, Xte,
                             yte, seed, pi_t, _sym_extra(sym, Xtr, ytr))


# -------------------------------------------------------------------------------------- VQC
class VQC:
    """Z or ZZ feature map (1 rep) -> L x [RY, RZ on every qubit; CNOT ring] -> <Z_0> -> affine logit.

    Batched statevector simulation in torch (CPU or CUDA). The feature-map states do not depend on
    trainable parameters, so they are simulated once and cached; `tests/test_quantum.py` checks the
    circuit against PennyLane.
    """

    def __init__(self, n_qubits, layers=2, steps=100, lr=0.2, scale=0.25, seed=0, device="cpu", kind="z", single=False, reupload=False):
        self.n, self.L, self.steps, self.lr, self.scale, self.seed, self.device = n_qubits, layers, steps, lr, scale, seed, device
        self.kind, self.single = kind, single            # single=True: complex64 / float32 (about 2x faster)
        self.reupload = reupload                         # re-apply the P(2x_i) data phases before every layer after the first

    def _ring_perm(self):
        n = self.n; idx = np.arange(2 ** n)
        bits = (idx[:, None] >> (n - 1 - np.arange(n))) & 1
        perm = idx.copy()                                   # compose CNOT(i, i+1 mod n) for i = 0..n-1
        for i in range(n):
            b = (perm[:, None] >> (n - 1 - np.arange(n))) & 1
            b[:, (i + 1) % n] ^= b[:, i]
            perm = (b << (n - 1 - np.arange(n))).sum(1)
        return perm, 1.0 - 2.0 * bits[:, 0]

    def _forward(self, psi, w, torch, diag=None):
        n = self.n; B = psi.shape[0]
        for l in range(self.L):
            if self.reupload and l > 0:
                psi = psi * diag
            for i in range(n):
                c, s = torch.cos(w[l, i, 0] / 2), torch.sin(w[l, i, 0] / 2)
                e = torch.exp(-0.5j * w[l, i, 1]); ec = torch.conj(e)
                # RZ(b) RY(a)
                g = torch.stack([torch.stack([e * c, -e * s]), torch.stack([ec * s, ec * c])])
                psi = torch.einsum("ab,xlbr->xlar", g.to(psi.dtype), psi.reshape(B, 2 ** i, 2, -1))
            psi = psi.reshape(B, -1)[:, self._inv]
        return (psi.abs() ** 2).to(self._z0.dtype) @ self._z0

    def _states(self, X, torch):
        S = qkernel.states_fast(self.scale * X, self.kind, 1)
        ct = torch.complex64 if self.single else torch.complex128
        bits, _ = qkernel._tables(self.n)
        diag = np.exp(1j * 2.0 * (self.scale * X) @ bits.T) if self.reupload else None    # P(2x_i) on every qubit
        return (torch.as_tensor(S, dtype=ct, device=self.device),
                None if diag is None else torch.as_tensor(diag, dtype=ct, device=self.device))

    def fit(self, X, y):
        import torch
        torch.manual_seed(self.seed)
        perm, z0 = self._ring_perm()
        self._inv = torch.as_tensor(np.argsort(perm), device=self.device)      # new[perm[k]] = old[k]
        self._z0 = torch.as_tensor(z0, dtype=torch.float64, device=self.device)
        (psi, diag), yt = self._states(X, torch), torch.as_tensor(y, dtype=torch.float64, device=self.device)
        self.w = torch.nn.Parameter(0.1 * torch.randn(self.L, self.n, 2, dtype=torch.float64, device=self.device))
        self.ab = torch.nn.Parameter(torch.tensor([3.0, 0.0], dtype=torch.float64, device=self.device))
        opt = torch.optim.Adam([self.w, self.ab], lr=self.lr)
        pw = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), dtype=torch.float64)
        for _ in range(self.steps):
            opt.zero_grad()
            logit = self.ab[0] * self._forward(psi, self.w, torch, diag) + self.ab[1]
            torch.nn.functional.binary_cross_entropy_with_logits(logit, yt, pos_weight=pw).backward()
            opt.step()
        return self

    def decision_function(self, X):
        import torch
        with torch.no_grad():
            psi, diag = self._states(X, torch)
            return (self.ab[0] * self._forward(psi, self.w, torch, diag) + self.ab[1]).cpu().numpy()


VQC_SCALE = {"z": 0.25, "zz": 0.1}     # v1: fixed from a training-pool-only pilot, not tuned per task


def vqc_scales(kind):
    if GRID == "v1":
        return [VQC_SCALE[kind]]
    return [0.01, 0.02, 0.05, 0.1, 0.25, 0.5] if GRID == "v3" else [0.05, 0.1, 0.25, 0.5]


def run_vqc(kind, Xtr, ytr, Xte, yte, seed, pi_t, device="cpu", steps=80, reupload=False, layers=2):
    """Variational classifier. v2 tunes the input scale by 3-fold CV on average precision, like every other
    model; the out-of-fold scores of the selected scale are reused for calibration (Platt scaling only
    rescales scores, so the test AUPRC does not depend on it)."""
    from sklearn.metrics import average_precision_score
    t0 = time.perf_counter(); n = Xtr.shape[1]; best = None
    for sc in vqc_scales(kind):
        kw = dict(steps=steps, seed=seed, device=device, kind=kind, scale=sc, single=True, reupload=reupload, layers=layers)
        oof = np.zeros(len(ytr))
        for a, b in _cv(seed + 1).split(Xtr, ytr):
            oof[b] = VQC(n, **kw).fit(Xtr[a], ytr[a]).decision_function(Xtr[b])
        ap_ = average_precision_score(ytr, oof)
        if best is None or ap_ > best[0]:
            best = (ap_, sc, kw, oof)
    _, sc, kw, oof = best
    s_te = VQC(n, **kw).fit(Xtr, ytr).decision_function(Xte)
    name = f"vqc_reup_{kind}" if reupload else f"vqc_{kind}"
    return _finish(name, yte, s_te, oof, ytr, time.perf_counter() - t0, pi_t,
                   dict(params=f"L={layers},steps={steps},scale={sc},reupload={reupload}"))


# --------------------------------------------------------------------- projected quantum kernel
PQK_SCALES = [0.25, 0.5, 1.0]


def run_pqk(kind, Xtr, ytr, Xte, yte, seed, pi_t, xp=np):
    """Projected quantum kernel (Huang et al. 2021): one-qubit Pauli expectations of the encoded state
    (3n features), then an RBF-kernel SVM. Input scale, gamma and C tuned by CV on training data only."""
    t0 = time.perf_counter(); best = None
    for sc in PQK_SCALES:
        Ftr = qkernel.projected_features(sc * Xtr, kind, 2, xp)
        g = 1.0 / Ftr.shape[1]
        gs = GridSearchCV(SVC(kernel="rbf", class_weight="balanced"), {"C": [0.1, 1, 10], "gamma": [0.3 * g, g, 3 * g]},
                          scoring="average_precision", cv=_cv(seed), refit=True).fit(Ftr, ytr)
        if best is None or gs.best_score_ > best[0]:
            best = (gs.best_score_, sc, gs.best_estimator_, Ftr)
    _, sc, est, Ftr = best
    oof = cross_val_predict(est, Ftr, ytr, cv=_cv(seed + 1), method="decision_function")
    s_te = est.decision_function(qkernel.projected_features(sc * Xte, kind, 2, xp))
    return _finish(f"pqk_{kind}", yte, s_te, oof, ytr, time.perf_counter() - t0, pi_t,
                   dict(params=f"scale={sc},C={est.C},gamma={est.gamma:.4f}"))


# ------------------------------------------------------------------------- deep-learning references
def run_transfer_mlp(Ftr, ytr, Fte, yte, seed, pi_t):
    """Transfer learning, the standard modern recipe: frozen pretrained DenseNet-121 embedding
    (all 1,024 dimensions, standardized) + a small neural-network head."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    est = make_pipeline(StandardScaler(), MLPClassifier(max_iter=200, early_stopping=False, random_state=seed))
    grid = {"mlpclassifier__hidden_layer_sizes": [(64,), (256,)], "mlpclassifier__alpha": [1e-2, 1.0]}
    return run_sklearn("dl_transfer", est, grid, Ftr, ytr, Fte, yte, seed, pi_t)


def run_linear_probe(Ftr, ytr, Fte, yte, seed, pi_t):
    """Linear probe: L2 logistic regression on all 1,024 standardized DenseNet features, the standard
    transfer-learning baseline. Same C grid as the other logistic regressions."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    est = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
    grid = {"logisticregression__C": list(np.logspace(-5, 3, 18)) if GRID != "v1" else [0.01, 0.1, 1, 10]}
    return run_sklearn("linear_probe", est, grid, Ftr, ytr, Fte, yte, seed, pi_t)


def _small_cnn(torch):
    nn = torch.nn
    def blk(i, o):
        return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
    return nn.Sequential(*blk(1, 16), *blk(16, 16), nn.MaxPool2d(2),          # 28 -> 14
                         *blk(16, 32), *blk(32, 32), nn.MaxPool2d(2),         # 14 -> 7
                         *blk(32, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))


def run_cnn(Itr, ytr, Ite, yte, seed, pi_t, device="cpu", epochs=25, patience=6, batch=64, size=128):
    """End-to-end CNN trained from scratch on the raw 28x28 images (no pretrained encoder, no PCA).
    Augmentation: random 2-px shifts. Class-weighted loss. Early stopping on hold-out AP."""
    import torch
    t0 = time.perf_counter()
    torch.manual_seed(seed); g = np.random.default_rng(seed)
    a, b = train_test_split(np.arange(len(ytr)), test_size=0.2, stratify=ytr, random_state=seed)
    def to_t(I):
        x = torch.as_tensor(I, dtype=torch.float32, device=device).unsqueeze(1) / 255.0
        if x.shape[-1] > size:                           # full-resolution data (CheXpert): train the CNN at `size` px
            x = torch.nn.functional.interpolate(x, size=(size, size), mode="area")
        return x
    Xa, Xb = to_t(Itr[a]), to_t(Itr[b])               # the test set stays uint8 and is converted in chunks
    ya = torch.as_tensor(ytr[a], dtype=torch.float32, device=device)
    net = _small_cnn(torch).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    pw = torch.tensor((len(a) - ytr[a].sum()) / max(ytr[a].sum(), 1), device=device)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)

    def predict(X):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(X[i:i + 512] if torch.is_tensor(X) else to_t(np.asarray(X[i:i + 512]))).squeeze(1)
                              for i in range(0, len(X), 512)]).cpu().numpy()
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        net.train()
        order = torch.as_tensor(g.permutation(len(a)), device=device)
        for i in range(0, len(a), batch):
            idx = order[i:i + batch]
            x = Xa[idx]
            dx, dy = g.integers(-2, 3, 2)
            x = torch.roll(x, shifts=(int(dx), int(dy)), dims=(2, 3))
            opt.zero_grad(); lossf(net(x).squeeze(1), ya[idx]).backward(); opt.step()
        ap = average_precision_score(ytr[b], predict(Xb))
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    s_val, s_te = predict(Xb), predict(Ite)
    return _finish("dl_cnn", yte, s_te, s_val, ytr[b], time.perf_counter() - t0, pi_t,
                   dict(params=f"epochs_run={ep + 1},best_val_ap={best:.3f}"))
