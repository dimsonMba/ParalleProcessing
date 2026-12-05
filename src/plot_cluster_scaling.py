"""Cluster scaling figure from slurm/04_scaling.sbatch output (1-64 MPI ranks).

Reads  ../results/bench_kernel_cluster.jsonl          (quantum kernel, strong + weak scaling)
       ../results/scal_sweep_<P>/run_meta.jsonl        (experiment sweep, strong scaling)
Writes ../figs/cluster_scaling.png and ../results/cluster_scaling.csv, and prints an Amdahl fit
(serial fraction f from 1/S = f + (1-f)/P) for each strong-scaling curve.
    python plot_cluster_scaling.py
"""
import glob, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, F = Path("../results"), Path("../figs"); F.mkdir(exist_ok=True)


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []


rows = []
for r in jl(R / "bench_kernel_cluster.jsonl"):
    rows.append(dict(part="Quantum kernel (MPI rows)", label=r["label"], P=r["ranks"], wall=r["wall"]))
for d in glob.glob(str(R / "scal_sweep_*")):
    m = re.search(r"scal_sweep_(\d+)$", d)
    meta = jl(Path(d) / "run_meta.jsonl")
    if m and meta:
        rows.append(dict(part="Experiment sweep (MPI master-worker)", label="strong", P=int(m.group(1)), wall=meta[-1]["wall"]))
df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("no cluster scaling results yet (run slurm/04_scaling.sbatch)")
df = df.groupby(["part", "label", "P"], as_index=False).wall.median()


def amdahl_f(P, S):
    P, S = np.asarray(P, float), np.asarray(S, float)
    x, y = 1 - 1 / P, 1 / S - 1 / P                     # 1/S - 1/P = f (1 - 1/P)
    return float(np.clip((x @ y) / max(x @ x, 1e-12), 0, 1)) if len(P) > 1 else float("nan")


out = []
for (part, label), g in df.groupby(["part", "label"]):
    g = g.sort_values("P"); t1 = g.wall.iloc[0] if g.P.iloc[0] == 1 else np.nan
    g = g.assign(speedup=t1 / g.wall, efficiency=(t1 / g.wall / g.P) if label == "strong" else t1 / g.wall)
    out.append(g)
res = pd.concat(out); res.to_csv(R / "cluster_scaling.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
Pmax = int(res.P.max()); xs = np.array([1, Pmax])
ax[0].plot(xs, xs, color="#999999", ls="--", lw=1, label="ideal")
for (part, label), g in res.groupby(["part", "label"]):
    if label != "strong":
        continue
    f = amdahl_f(g.P, g.speedup)
    ax[0].plot(g.P, g.speedup, marker="o", label=f"{part}  (Amdahl serial fraction {f:.3f})")
    print(f"{part}: speedup at {int(g.P.max())} ranks = {g.speedup.iloc[-1]:.1f}x, Amdahl f = {f:.4f}, max possible = {1 / f if f > 0 else float('inf'):.0f}x")
ax[0].set(xscale="log", yscale="log", xlabel="MPI ranks", ylabel="speedup vs 1 rank", title="Strong scaling (fixed problem)")
ax[0].legend(fontsize=7)
for (part, label), g in res.groupby(["part", "label"]):
    ax[1].plot(g.P, g.efficiency, marker="o", ls="-" if label == "strong" else "--", label=f"{part}, {label}")
ax[1].axhline(1, color="#999999", ls="--", lw=1)
ax[1].set(xscale="log", ylim=(0, 1.15), xlabel="MPI ranks", ylabel="parallel efficiency", title="Efficiency (weak: time(1)/time(P))")
ax[1].legend(fontsize=7)
for a in ax:
    a.set_xticks([p for p in [1, 2, 4, 8, 16, 32, 64] if p <= Pmax]); a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
fig.tight_layout(); fig.savefig(F / "cluster_scaling.png", dpi=200)
print("wrote", F / "cluster_scaling.png", "and", R / "cluster_scaling.csv")
