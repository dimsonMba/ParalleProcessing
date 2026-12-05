"""Standardise + PCA (fit on the unlabeled training pool only). Shared-memory parallel: the
covariance / eigendecomposition run in multi-threaded BLAS/LAPACK (set OMP_NUM_THREADS).

Modes
  flat   (default) features.npy (N, D)        -> (N, k)     one PCA (Phase 1 behaviour, unchanged)
  zones  features_zones.npy (N, 6, D)         -> (N, 6, k)  one PCA per lung zone, each fitted on the
                                                            training pool's rows of that zone
  halves features_zones.npy (N, 6, D)         -> (N, 2, k)  zones pooled into left / right image halves
                                                            (zones.halves_from_zones), then ONE PCA fitted
                                                            on both halves of the training pool together,
                                                            so left and right vectors share coordinates and
                                                            can be compared (left-right symmetry design)
"""
import argparse, json, os, time
import numpy as np


def fit_pca(F, tr, k):
    """Standardize with training-pool statistics, project on the top-k training-pool PCs, rescale every
    PC to unit training-pool variance. Returns (Z, params, explained-variance ratio of the top k)."""
    F = F.astype(np.float64)
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-8
    Fs = (F - mu) / sd
    C = Fs[tr].T @ Fs[tr] / tr.sum()                   # threaded BLAS syrk/gemm
    w, V = np.linalg.eigh(C); order = np.argsort(w)[::-1][:k]
    Z = Fs @ V[:, order]; zsd = Z[tr].std(0)
    Z /= zsd                                            # unit-variance PCs (train-pool statistics)
    return Z, dict(mu=mu, sd=sd, V=V[:, order], zsd=zsd), w[order] / w.sum()


def zone_pca(Fz, tr, k):
    """(N, Z, D) -> (N, Z, k): an independent PCA per zone, fitted on training-pool rows only."""
    out, params, ev = [], [], []
    for j in range(Fz.shape[1]):
        Z, p, e = fit_pca(Fz[:, j, :], tr, k)
        out.append(Z); params.append(p); ev.append(e)
    return np.stack(out, axis=1), params, np.array(ev)


def shared_pca(Fh, tr, k):
    """(N, S, D) -> (N, S, k): one PCA fitted on the stacked training-pool rows of every slice S
    (e.g. left and right half), applied to every slice."""
    N, S, D = Fh.shape
    flat = Fh.reshape(N * S, D)
    Z, p, e = fit_pca(flat, np.repeat(tr, S), k)
    return Z.reshape(N, S, k), p, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--mode", choices=["flat", "zones", "halves"], default="flat")
    a = ap.parse_args()
    t0 = time.perf_counter()
    F = np.load(a.feats); tr = np.load(a.split) == 0
    pfile = a.out.replace(".npy", "_params.npz")
    if a.mode == "flat":
        Z, p, ev = fit_pca(F, tr, a.k)
        np.savez(pfile, **p)
    elif a.mode == "zones":
        assert F.ndim == 3, "zones mode expects (N, 6, D) features_zones.npy"
        Z, ps, ev = zone_pca(F, tr, a.k)
        np.savez(pfile, **{f"{key}_{j}": v for j, p in enumerate(ps) for key, v in p.items()})
        ev = ev.mean(0)                                 # report the zone-averaged spectrum
    else:
        import zones
        assert F.ndim == 3 and F.shape[1] == 6, "halves mode expects (N, 6, D) features_zones.npy"
        Z, p, ev = shared_pca(zones.halves_from_zones(F), tr, a.k)
        np.savez(pfile, **p)
    np.save(a.out, Z.astype(np.float64))
    cum = ev.cumsum()
    log = dict(mode=a.mode, seconds=time.perf_counter() - t0, threads=os.environ.get("OMP_NUM_THREADS", "default"),
               explained_var=cum[[i for i in (3, 5, 7, a.k - 1) if i < a.k]].tolist(), n=int(len(F)),
               dim=int(F.shape[-1]), shape=list(Z.shape))
    print(json.dumps(log))


if __name__ == "__main__":
    main()
