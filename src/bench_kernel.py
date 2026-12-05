"""Scaling benchmark for the quantum-kernel Gram matrix (n x n, symmetric: n(n+1)/2 circuits).

  mpiexec -n P python bench_kernel.py --mode pair_mpi --n 200     one overlap circuit per entry, rows
                                                                  scattered over ranks, blocks gathered
  python bench_kernel.py --mode pair_joblib --workers K --n 200   same work, shared-memory process pool
  python bench_kernel.py --mode states --n 200 [--gpu]            cached statevectors + BLAS overlap
Every run is checked against the closed-form kernel and appends one JSON line to --out.
"""
import argparse, json, os, time
ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="pair_mpi"); ap.add_argument("--n", type=int, default=200)
ap.add_argument("--qubits", type=int, default=8); ap.add_argument("--kind", default="zz")
ap.add_argument("--device", default="lightning.qubit"); ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--gpu", action="store_true")
ap.add_argument("--z", default="../data/pca64.npy"); ap.add_argument("--out", default="../results/bench_kernel.jsonl")
ap.add_argument("--label", default="")
a = ap.parse_args()
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = str(a.threads)
import numpy as np
import qkernel
from common import host, max_rss_mb


def data():
    if os.path.exists(a.z):
        return 0.5 * np.load(a.z)[:a.n, :a.qubits]
    return 0.5 * np.random.default_rng(0).normal(size=(a.n, a.qubits))


def record(wall, K, ranks, extra=None):
    X = data(); Kref = qkernel.quantum_kernel(X, None, a.kind)
    iu = np.triu_indices(a.n)
    rec = dict(mode=a.mode, n=a.n, qubits=a.qubits, kind=a.kind, device=a.device, ranks=ranks, threads=a.threads,
               wall=wall, entries=len(iu[0]), entries_per_s=len(iu[0]) / wall, max_err=float(np.abs(K[iu] - Kref[iu]).max()),
               host=host(), max_rss_mb=max_rss_mb(), label=a.label, **(extra or {}))
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


if a.mode == "pair_mpi":
    from mpi4py import MPI
    comm = MPI.COMM_WORLD; rank, size = comm.Get_rank(), comm.Get_size()
    comm.Barrier(); t0 = MPI.Wtime()
    X = data() if rank == 0 else None
    X = comm.bcast(X, root=0)
    # interleaved rows balance the triangular workload (row i has n-i entries)
    rows = comm.scatter([list(range(r, a.n, size)) for r in range(size)] if rank == 0 else None, root=0)
    t1 = MPI.Wtime()
    block = qkernel.pair_circuit_rows(X, X, rows, a.kind, 2, a.device, symmetric=True)
    t_compute = MPI.Wtime() - t1
    parts = comm.gather((rows, block, t_compute), root=0)
    if rank == 0:
        K = np.zeros((a.n, a.n))
        for rws, blk, _ in parts:
            K[rws] = blk
        wall = MPI.Wtime() - t0
        tc = [p[2] for p in parts]
        record(wall, K, size, dict(compute_max=max(tc), compute_sum=sum(tc), overhead=wall - max(tc)))
elif a.mode == "pair_joblib":
    from joblib import Parallel, delayed
    X = data(); t0 = time.perf_counter()
    chunks = [list(range(r, a.n, a.workers)) for r in range(a.workers)]
    blocks = Parallel(n_jobs=a.workers)(delayed(qkernel.pair_circuit_rows)(X, X, c, a.kind, 2, a.device, True) for c in chunks)
    K = np.zeros((a.n, a.n))
    for c, b in zip(chunks, blocks):
        K[c] = b
    record(time.perf_counter() - t0, K, a.workers)
elif a.mode == "states":
    xp = np
    if a.gpu:
        import cupy as xp
    X = data(); t0 = time.perf_counter()
    K = qkernel.quantum_kernel(X, None, a.kind, 2, xp)
    record(time.perf_counter() - t0, K, 1, dict(backend="cupy" if a.gpu else "numpy"))
