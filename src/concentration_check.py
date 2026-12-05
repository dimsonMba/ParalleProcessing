"""Kernel concentration check for the Phase 2 designs, to run BEFORE any big sweep.

For every design, qubit count and bandwidth in the tuning grid it reports the mean and standard deviation
of the off-diagonal Gram entries on a training-pool subsample (the same statistic as
results/kernel_concentration.json for the Phase 1 QSVM). A design whose off-diagonal entries collapse to
a constant (std ~ 0, mean ~ 0 or ~ 1) at every grid point cannot learn anything, whatever the sweep says.
For the left-right designs it also reports the mean / std of the per-image symmetry score.

    python concentration_check.py --zones ../data/pca_zones.npy --halves ../data/pca_halves.npy \
        --split ../data/split.npy --out ../results/kernel_concentration_phase2.json
    python concentration_check.py --synthetic --out /dev/stdout       # smoke test, no data needed
"""
from __future__ import annotations

import argparse, json

import numpy as np

import models
import qkernel


def _stats(K):
    off = K[~np.eye(len(K), dtype=bool)]
    return dict(mean=float(off.mean()), std=float(off.std()))


def check(Zz=None, Zh=None, Z=None, qubits=(4, 6), grid="v2"):
    """Returns {design: {d: {bandwidth: {mean, std[, sym_mean, sym_std]}}}}."""
    models.set_grid(grid)
    out = {}

    def put(name, d, p, rec):
        out.setdefault(name, {}).setdefault(str(d), {})[f"{p:.4g}"] = rec

    for d in qubits:
        if Z is not None:                                 # Phase 1 reference on the flat PCA features
            for kind in ("z", "zz"):
                for sc in models.qsvm_scales():
                    put(f"qsvm_{kind}", d, sc, _stats(qkernel.quantum_kernel(sc * Z[:, :d], None, kind)))
        if Zz is not None:
            X = Zz[:, :, :d]
            for kind in ("z", "zz"):
                for sc in models.qsvm_scales():
                    Ks = qkernel.zone_kernels(sc * X, None, kind)
                    for rule in ("sum", "prod"):
                        put(f"rqk_{kind}_{rule}", d, sc, _stats(qkernel.combine_zone_kernels(Ks, rule)))
            for g in models.rbf_gammas(d):
                Ks = qkernel.rbf_zone_kernels(X, None, g)
                for rule in ("sum", "prod"):
                    put(f"rrbf_{rule}", d, g, _stats(qkernel.combine_zone_kernels(Ks, rule)))
        if Zh is not None:
            X = Zh[:, :, :d]
            for kind in ("z", "zz"):
                for sc in models.qsvm_scales():
                    s = qkernel.lr_symmetry_quantum(sc * X, kind)
                    put(f"lrq_{kind}", d, sc, dict(**_stats(qkernel.lr_standard_quantum(sc * X, None, kind)),
                                                   sym_mean=float(s.mean()), sym_std=float(s.std())))
            for g in models.rbf_gammas(2 * d):
                s = np.exp(-g * ((X[:, 0] - X[:, 1]) ** 2).sum(1))
                K = qkernel.combine_zone_kernels(qkernel.rbf_zone_kernels(X, None, g), "prod")
                put("lrc_rbf", d, g, dict(**_stats(K), sym_mean=float(s.mean()), sym_std=float(s.std())))
    return out


def summary(res):
    """One line per design and qubit count: the grid point with the largest off-diagonal spread."""
    lines = []
    for name, by_d in res.items():
        for d, by_p in by_d.items():
            p, r = max(by_p.items(), key=lambda kv: kv[1]["std"])
            lines.append(f"{name:12s} d={d:>2s}  best spread at {p:>7s}: mean={r['mean']:.3f} std={r['std']:.3f}"
                         + (f"  sym={r['sym_mean']:.3f}+-{r['sym_std']:.3f}" if "sym_mean" in r else ""))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zones"); ap.add_argument("--halves"); ap.add_argument("--z", help="flat PCA, Phase 1 reference")
    ap.add_argument("--split", help="split.npy: subsample the training pool (split == 0) only")
    ap.add_argument("--n", type=int, default=300, help="images in the subsample")
    ap.add_argument("--qubits", nargs="+", type=int, default=[4, 6])
    ap.add_argument("--grid", choices=["v1", "v2", "v3"], default="v2")
    ap.add_argument("--synthetic", action="store_true", help="random unit-variance features (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    if a.synthetic:
        k = max(a.qubits)
        Zz, Zh, Z = rng.normal(size=(a.n, 6, k)), rng.normal(size=(a.n, 2, k)), rng.normal(size=(a.n, k))
    else:
        load = lambda p: np.load(p, mmap_mode="r") if p else None
        Zz, Zh, Z = load(a.zones), load(a.halves), load(a.z)
        N = len(next(x for x in (Zz, Zh, Z) if x is not None))
        pool = np.flatnonzero(np.load(a.split) == 0) if a.split else np.arange(N)
        rows = np.sort(rng.choice(pool, min(a.n, len(pool)), replace=False))
        Zz, Zh, Z = (None if x is None else np.asarray(x[rows], dtype=np.float64) for x in (Zz, Zh, Z))
    res = check(Zz, Zh, Z, a.qubits, a.grid)
    with open(a.out, "w") as f:
        json.dump(dict(n=a.n, qubits=a.qubits, grid=a.grid, synthetic=a.synthetic, designs=res), f, indent=1)
    print(summary(res), flush=True)


if __name__ == "__main__":
    main()
