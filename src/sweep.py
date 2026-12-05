"""Rare-data sweep: (condition x positive-count x seed x qubits) tasks, every model per task.

Launch modes
  mpiexec -n P python sweep.py --schedule dynamic ...   master-worker, non-blocking isend/irecv, largest-task-first
  mpiexec -n P python sweep.py --schedule static  ...   cost-balanced partition, comm.scatter / comm.gather
  python sweep.py --array-index $SLURM_ARRAY_TASK_ID --array-size N ...   Slurm job array, no MPI
Each rank appends one JSON line per (task, model) with metrics, runtime, peak RSS and host; finished
tasks are skipped on restart. Models that do not depend on the qubit count (deep-learning references,
64-PC logistic regression) run once per sample, in the task with the smallest qubit count.
"""
from __future__ import annotations

import argparse, itertools, json, os, sys, time, zlib
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data"); ap.add_argument("--z", default="../data/pca64.npy")
ap.add_argument("--feats", default="../data/feat_densenet_mimic/features.npy")
ap.add_argument("--zones", default="../data/pca_zones.npy", help="(N, 6, k) per-zone PCA (reduce.py --mode zones); rqk_*/rrbf_* models")
ap.add_argument("--halves", default="../data/pca_halves.npy", help="(N, 2, k) left/right shared PCA (reduce.py --mode halves); lrq_*/lrc_* models")
ap.add_argument("--out", required=True)
ap.add_argument("--conditions", nargs="+", default=["pneumothorax"])
ap.add_argument("--n_pos", nargs="+", type=int, default=[25, 50, 100, 250, 500])
ap.add_argument("--qubits", nargs="+", type=int, default=[4, 6, 8])
ap.add_argument("--seeds", type=int, default=8); ap.add_argument("--n_neg", type=int, default=1000)
ap.add_argument("--models", nargs="+", default=["logreg", "svm_rbf", "mlp", "qsvm_z", "qsvm_zz", "vqc_z", "vqc_zz",
                                                "logreg_pca64", "linear_probe", "dl_transfer", "dl_cnn"])
ap.add_argument("--grid", choices=["v1", "v2", "v3"], default="v2",
                help="v1 = Phase 1 tuning grids; v2 = widened, equal-size grids; v3 = v2 + 9-value SVM C grid and 6 VQC scales")
ap.add_argument("--no-scores", action="store_true", help="do not save per-image test scores")
ap.add_argument("--list-tasks", action="store_true", help="print the cost-ordered task list as JSON and exit")
ap.add_argument("--schedule", choices=["dynamic", "static"], default="dynamic")
ap.add_argument("--threads", type=int, default=1, help="BLAS / torch threads per rank")
ap.add_argument("--array-index", type=int, default=None); ap.add_argument("--array-size", type=int, default=1)
ap.add_argument("--gpu", action="store_true", help="CuPy kernels + CUDA VQC/CNN")
ap.add_argument("--vqc-steps", type=int, default=80)
ap.add_argument("--reduce", choices=["pca", "pls"], default="pca", help="pls = label-aware reduction fitted on each training sample")
ap.add_argument("--test_data", default=None, help="cross-dataset test: another data dir (labels.npy, split.npy, pool_info.json)")
ap.add_argument("--test_z", default=None, help="that dataset's features projected with THIS dataset's PCA (apply_pca.py)")
ap.add_argument("--max_test", type=int, default=0, help="cap the test set (fixed random subset) for very large datasets")
ap.add_argument("--test_feats", default=None); ap.add_argument("--test_split", default="test", choices=["test", "valid", "all"])
a = ap.parse_args()
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = str(a.threads)                      # before numpy is imported

import numpy as np
from common import LABELS, host, max_rss_mb

TAG_READY, TAG_TASK, TAG_STOP = 1, 2, 3
ONCE_PER_SAMPLE = {"logreg_pca64", "linear_probe", "dl_transfer", "dl_cnn"}
# Phase 2 designs. Zone models use d qubits PER ZONE (6 small circuits), left-right models d qubits per half.
ZONE_MODELS = {"rqk_z_sum", "rqk_z_prod", "rqk_zz_sum", "rqk_zz_prod", "rrbf_sum", "rrbf_prod"}
LR_MODELS = {"lrq_z", "lrq_zz", "lrc_rbf", "lrc_cos"}
SPLIT_CODE = {"test": 1, "valid": 2}


# Mean seconds per model fit measured on Babbage (job 91907, v1 grids, ~1,250 training images), by qubit
# count. The old cost formula, (n_pos + n_neg)^2 * 2^d, ignored the deep-learning models that run only in
# the smallest-d task and the VQC's steep growth with d, so 4-qubit tasks (~650 s) were queued behind
# 6-qubit tasks (~140 s). Longest-processing-time-first only helps if the estimate orders tasks correctly.
MODEL_SECONDS = {"logreg": {4: 0.4, 6: 0.4, 8: 0.4}, "svm_rbf": {4: 3.2, 6: 3.1, 8: 3.3}, "mlp": {4: 26.8, 6: 23.5, 8: 26.1},
                 "qsvm_z": {4: 4.1, 6: 4.6, 8: 17.0}, "qsvm_zz": {4: 4.3, 6: 4.8, 8: 19.6},
                 "vqc_z": {4: 15.9, 6: 32.7, 8: 277.6}, "vqc_zz": {4: 16.9, 6: 30.4, 8: 251.8},
                 "logreg_pca64": 0.7, "linear_probe": 15.0, "dl_transfer": 308.2, "dl_cnn": 98.4}
# Phase 2: GUESSED, not measured (no NIH 224 px features yet). Per scale a zone model builds 6 small Gram
# matrices instead of one, and the SVM CV part is the same as qsvm_*, so the quantum ones are set to about
# 2x qsvm_* at 4-6 qubits and 4x at 8 (six 2^8 state batches); the RBF controls to about svm_rbf + 6 Gram
# builds. Left-right models build two half kernels plus the symmetry scores: about 1.5x qsvm_*.
# Replace with measured means after the first ACES run.
MODEL_SECONDS.update({
    "rqk_z_sum": {4: 9.0, 6: 10.0, 8: 70.0}, "rqk_z_prod": {4: 9.0, 6: 10.0, 8: 70.0},
    "rqk_zz_sum": {4: 9.0, 6: 10.0, 8: 80.0}, "rqk_zz_prod": {4: 9.0, 6: 10.0, 8: 80.0},
    "rrbf_sum": {4: 6.0, 6: 6.0, 8: 6.5}, "rrbf_prod": {4: 6.0, 6: 6.0, 8: 6.5},
    "lrq_z": {4: 6.5, 6: 7.0, 8: 28.0}, "lrq_zz": {4: 6.5, 6: 7.5, 8: 30.0},
    "lrc_rbf": {4: 4.5, 6: 4.5, 8: 4.5}, "lrc_cos": {4: 4.5, 6: 4.5, 8: 4.5}})
V2_FACTOR = {"logreg": 4.5, "svm_rbf": 2.0, "mlp": 4.5, "qsvm_z": 1.5, "qsvm_zz": 1.5, "vqc_z": 3.3, "vqc_zz": 3.3,
             "linear_probe": 4.5}                       # settings ratio v2/v1 (fits scale with settings)
V2_FACTOR.update({m: 1.5 for m in ZONE_MODELS | LR_MODELS})   # 18 vs 12 settings, like qsvm_*
V3_FACTOR = dict(V2_FACTOR, svm_rbf=6.0, qsvm_z=2.5, qsvm_zz=2.5, vqc_z=5.0, vqc_zz=5.0)  # 3x C values; 6/4 VQC scales


def task_cost(t, models, n_neg, d_min, grid="v2"):
    """Predicted seconds for one task: sum of per-model times, linear in the training-set size."""
    size = (t["n_pos"] + n_neg) / 1250.0
    c = 0.0
    for m in models:
        if m in ONCE_PER_SAMPLE:
            if t["d"] != d_min:
                continue
            base = MODEL_SECONDS.get(m, 10.0)
        else:
            tab = MODEL_SECONDS.get(m, {})
            base = tab.get(t["d"], 10.0 * 2 ** (t["d"] - 4)) if isinstance(tab, dict) else tab
        c += base * size * {"v2": V2_FACTOR, "v3": V3_FACTOR}.get(grid, {}).get(m, 1.0)
    return c


def build_tasks():
    ts = [dict(cond=c, n_pos=n, seed=s, d=d) for c, n, s, d in
          itertools.product(a.conditions, a.n_pos, range(a.seeds), a.qubits)]
    for t in ts:
        t["id"] = f"{t['cond']}|{t['n_pos']}|{t['seed']}|{t['d']}"
        t["cost"] = task_cost(t, a.models, a.n_neg, min(a.qubits), a.grid)
    return sorted(ts, key=lambda t: -t["cost"])


class Runner:
    def __init__(self, rank):
        import torch
        torch.set_num_threads(a.threads)
        self.rank = rank
        self.Z = np.load(a.z); self.Y = np.load(f"{a.data}/labels.npy"); self.split = np.load(f"{a.data}/split.npy")
        self.info = json.load(open(f"{a.data}/pool_info.json"))
        self.names = self.info.get("label_names", LABELS)
        need = set(a.models) & ONCE_PER_SAMPLE
        self.F = np.load(a.feats) if need & {"dl_transfer", "linear_probe"} else None
        self.I = np.load(f"{a.data}/images.npy", mmap_mode="r") if "dl_cnn" in need else None
        self.Zz = np.load(a.zones) if set(a.models) & ZONE_MODELS else None
        self.Zh = np.load(a.halves) if set(a.models) & LR_MODELS else None
        self.T = None
        if a.test_data:
            if set(a.models) & (ZONE_MODELS | LR_MODELS):
                raise SystemExit("zone / left-right models do not support --test_data yet")                                  # cross-dataset: test set comes from another dataset
            ti = json.load(open(f"{a.test_data}/pool_info.json"))
            sp = np.load(f"{a.test_data}/split.npy")
            sel = np.ones(len(sp), bool) if a.test_split == "all" else sp == SPLIT_CODE[a.test_split]
            self.T = dict(Z=np.load(a.test_z)[sel], Y=np.load(f"{a.test_data}/labels.npy")[sel], names=ti.get("label_names", LABELS),
                          F=np.load(a.test_feats)[sel] if a.test_feats and need & {"dl_transfer", "linear_probe"} else None,
                          I=np.load(f"{a.test_data}/images.npy", mmap_mode="r")[sel] if "dl_cnn" in need else None,
                          tag=os.path.basename(os.path.normpath(a.test_data)))
        self.out = Path(a.out); self.out.mkdir(parents=True, exist_ok=True)
        self.f = open(self.out / f"rank_{rank:04d}.jsonl", "a")
        self.xp = np; self.dev = "cpu"
        if a.gpu:
            import cupy
            self.xp, self.dev = cupy, "cuda"

    def run(self, t):
        import models
        models.set_grid(a.grid)
        t0 = time.perf_counter()
        yf = self.Y[:, self.names.index(t["cond"])].astype(float)          # NaN = excluded for this finding
        tr = (self.split == 0) & ~np.isnan(yf); y = np.nan_to_num(yf).astype(int)
        rng = np.random.default_rng([zlib.crc32(t["cond"].encode()), t["n_pos"], t["seed"]])   # same sample for every d
        idx = np.r_[rng.choice(np.flatnonzero(tr & (y == 1)), t["n_pos"], replace=False),
                    rng.choice(np.flatnonzero(tr & (y == 0)), a.n_neg, replace=False)]
        d, seed, pi_t = t["d"], t["seed"], self.info["natural_prev"][t["cond"]]
        if self.T is None:
            te = (self.split == 1) & ~np.isnan(yf)
            if a.max_test and te.sum() > a.max_test:     # same fixed subset for every task
                keep = np.random.default_rng(12345).choice(np.flatnonzero(te), a.max_test, replace=False)
                te = np.zeros_like(te); te[keep] = True
            Zte, yte, Fte, test_tag = self.Z[te], y[te], (self.F[te] if self.F is not None else None), "same"
            Ite = self.I[np.flatnonzero(te)] if self.I is not None else None
        else:
            tf = self.T["Y"][:, self.T["names"].index(t["cond"])].astype(float); ok = ~np.isnan(tf)
            Zte, yte, test_tag = self.T["Z"][ok], tf[ok].astype(int), self.T["tag"]
            Fte = self.T["F"][ok] if self.T["F"] is not None else None
            Ite = self.T["I"][ok] if self.T["I"] is not None else None
        if a.reduce == "pls":                            # label-aware reduction, fitted on the training sample only
            from sklearn.cross_decomposition import PLSRegression
            pls = PLSRegression(n_components=d, scale=True).fit(self.Z[idx], y[idx])
            Xtr, Xte = pls.transform(self.Z[idx]), pls.transform(Zte)
            s_ = Xtr.std(0) + 1e-9; Xtr, Xte = Xtr / s_, Xte / s_
        else:
            Xtr, Xte = self.Z[idx, :d], Zte[:, :d]
        ytr = y[idx]
        if self.Zz is not None:                          # zone features: first d PCs of every zone
            assert self.Zz.shape[2] >= d, f"--zones has {self.Zz.shape[2]} PCs per zone, need {d}"
            Ztr_z, Zte_z = self.Zz[idx, :, :d], self.Zz[te, :, :d]
        if self.Zh is not None:
            assert self.Zh.shape[2] >= d, f"--halves has {self.Zh.shape[2]} PCs per half, need {d}"
            Ztr_h, Zte_h = self.Zh[idx, :, :d], self.Zh[te, :, :d]
        recs = []
        cl = models.classical_models(d, seed)
        for m in a.models:
            if m in ONCE_PER_SAMPLE and d != min(a.qubits):
                continue
            if m in cl:
                r = models.run_sklearn(m, *cl[m], Xtr, ytr, Xte, yte, seed, pi_t)
            elif m.startswith("qsvm_"):
                r = models.run_qsvm(m.split("_")[1], Xtr, ytr, Xte, yte, seed, pi_t, self.xp)
            elif m.startswith("vqc_reup_"):
                r = models.run_vqc(m.split("_")[2], Xtr, ytr, Xte, yte, seed, pi_t, self.dev, a.vqc_steps, reupload=True, layers=3)
            elif m.startswith("vqc_"):
                r = models.run_vqc(m.split("_")[1], Xtr, ytr, Xte, yte, seed, pi_t, self.dev, a.vqc_steps)
            elif m in ZONE_MODELS and m.startswith("rqk_"):
                _, kind, rule = m.split("_")
                r = models.run_regional_qsvm(kind, rule, Ztr_z, ytr, Zte_z, yte, seed, pi_t, self.xp)
            elif m in ZONE_MODELS:
                r = models.run_regional_rbf(m.split("_")[1], Ztr_z, ytr, Zte_z, yte, seed, pi_t)
            elif m in LR_MODELS and m.startswith("lrq_"):
                r = models.run_lr_qsvm(m.split("_")[1], Ztr_h, ytr, Zte_h, yte, seed, pi_t, self.xp)
            elif m in LR_MODELS:
                r = models.run_lr_classical(m.split("_")[1], Ztr_h, ytr, Zte_h, yte, seed, pi_t)
            elif m.startswith("pqk_"):
                r = models.run_pqk(m.split("_")[1], Xtr, ytr, Xte, yte, seed, pi_t, self.xp)
            elif m == "logreg_pca64":
                r = models.run_sklearn(m, *cl["logreg"], self.Z[idx], ytr, Zte, yte, seed, pi_t)
            elif m == "linear_probe":
                r = models.run_linear_probe(self.F[idx], ytr, Fte, yte, seed, pi_t)
            elif m == "dl_transfer":
                r = models.run_transfer_mlp(self.F[idx], ytr, Fte, yte, seed, pi_t)
            elif m == "dl_cnn":
                r = models.run_cnn(np.asarray(self.I[idx]), ytr, Ite, yte, seed, pi_t, self.dev)
            else:
                raise ValueError(m)
            r.update(task=t["id"], cond=t["cond"], n_pos=t["n_pos"], seed=seed, d=d, n_train=len(idx), reduce=a.reduce,
                     test_set=test_tag, n_test=int(len(yte)), rank=self.rank, host=host(), max_rss_mb=max_rss_mb(), grid=a.grid)
            if m in ZONE_MODELS:
                r["reduce"] = "zone_pca"                 # --reduce does not apply: inputs are the per-zone PCs
            elif m in LR_MODELS:
                r["reduce"] = "halves_pca"
            recs.append(r)
        scores = {r["model"]: r.pop("_scores") for r in recs if "_scores" in r}
        if scores and not a.no_scores:                   # per-image test scores: enables a test-set bootstrap later
            sd = self.out / "scores"; sd.mkdir(exist_ok=True)
            fn = sd / (t["id"].replace("|", "_") + ".npz"); tmp = fn.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, y=yte.astype(np.int8), **scores)
            os.replace(tmp, fn)                          # atomic: a killed job never leaves a half-written file
        dt = time.perf_counter() - t0
        for r in recs:
            r["t_task"] = dt
            self.f.write(json.dumps(r) + "\n")
        self.f.flush()
        return dt


def done_ids():
    ids = set()
    for p in Path(a.out).glob("rank_*.jsonl"):
        ids |= {json.loads(l)["task"] for l in open(p) if l.strip()}
    return ids


def main():
    tasks = build_tasks()
    if a.list_tasks:
        print(json.dumps(tasks)); return
    if a.array_index is not None:                        # ---- Slurm job-array element
        todo = [t for t in tasks[a.array_index::a.array_size] if t["id"] not in done_ids()]
        r = Runner(a.array_index)
        for t in todo:
            r.run(t)
        return
    from mpi4py import MPI
    comm = MPI.COMM_WORLD; rank, size = comm.Get_rank(), comm.Get_size()
    t_start = MPI.Wtime()
    if rank == 0:
        skip = done_ids(); tasks = [t for t in tasks if t["id"] not in skip]
    runner = Runner(rank)
    t_setup = MPI.Wtime() - t_start
    busy = 0.0

    if a.schedule == "static" or size == 1:
        chunks = None
        if rank == 0:                                    # greedy cost balancing (tasks are cost-sorted)
            chunks = [[] for _ in range(size)]; load = [0.0] * size
            for t in tasks:
                k = load.index(min(load)); chunks[k].append(t); load[k] += t["cost"]
        mine = comm.scatter(chunks, root=0)
        for t in mine:
            busy += runner.run(t)
        stats = comm.gather(dict(rank=rank, busy=busy, n=len(mine), host=host(), rss=max_rss_mb()), root=0)
    else:
        if rank == 0:                                    # ---- master (also works when the pool is small)
            queue = list(tasks); active = size - 1; n0 = 0
            master_works = size <= 4
            recv = {w: comm.irecv(source=w, tag=TAG_READY) for w in range(1, size)}
            sends, drain = [], []
            while active or (queue and master_works):
                progressed = False
                for w, rq in list(recv.items()):
                    ok, _ = rq.test()                    # non-blocking poll
                    if not ok:
                        continue
                    progressed = True
                    if queue:
                        sends.append(comm.isend(queue.pop(0), dest=w, tag=TAG_TASK))
                        recv[w] = comm.irecv(source=w, tag=TAG_READY)
                    else:                        # the worker's prefetch leaves one READY unanswered: receive it,
                        sends.append(comm.isend(None, dest=w, tag=TAG_STOP)); del recv[w]; active -= 1
                        drain.append(comm.irecv(source=w, tag=TAG_READY))   # or UCX warns at MPI_Finalize
                if master_works and queue:
                    busy += runner.run(queue.pop()); n0 += 1          # master takes the cheapest remaining task
                elif not progressed:
                    time.sleep(0.002)
            MPI.Request.Waitall(sends + drain)
            mine_stats = dict(rank=0, busy=busy, n=n0, host=host(), rss=max_rss_mb())
        else:                                            # ---- worker
            n = 0
            comm.send(None, dest=0, tag=TAG_READY)       # prefetch: keep one task buffered so the worker
            while True:                                  # never idles while the master is busy computing
                comm.send(None, dest=0, tag=TAG_READY)
                st = MPI.Status(); t = comm.recv(source=0, tag=MPI.ANY_TAG, status=st)
                if st.Get_tag() == TAG_STOP:
                    break
                busy += runner.run(t); n += 1
            mine_stats = dict(rank=rank, busy=busy, n=n, host=host(), rss=max_rss_mb())
        stats = comm.gather(mine_stats, root=0)

    if rank == 0:
        wall = MPI.Wtime() - t_start
        meta = dict(ranks=size, schedule=a.schedule, threads=a.threads, wall=wall, setup=t_setup,
                    n_tasks=len(tasks), sum_busy=sum(s["busy"] for s in stats), per_rank=stats, argv=sys.argv[1:])
        with open(Path(a.out) / "run_meta.jsonl", "a") as f:
            f.write(json.dumps(meta) + "\n")
        print(json.dumps({k: meta[k] for k in ("ranks", "schedule", "wall", "n_tasks", "sum_busy")}), flush=True)


if __name__ == "__main__":
    main()
