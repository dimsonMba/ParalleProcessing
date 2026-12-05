"""Scaling table + figure from the benchmark JSONL files (local 2-core run, or cluster files with more ranks)."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "../results"; INK, MUTED, GRID, BLUE, BG = "#0b0b0b", "#52514e", "#e6e5e0", "#2a78d6", "#ffffff"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
bk = pd.DataFrame(jl(f"{R}/bench_kernel.jsonl"))
rows = []


def add(name, t1, tp, p):
    S = t1 / tp; f = max((p / S - 1) / (p - 1), 0.0)            # Amdahl serial fraction from one (p, S) point
    rows.append(dict(component=name, workers=p, t1_s=t1, tp_s=tp, speedup=S, efficiency=S / p, amdahl_serial_fraction=f,
                     amdahl_limit=(1 / f if f > 0 else np.inf), gustafson_scaled_speedup=p - f * (p - 1)))


s = bk[(bk["mode"] == "pair_mpi") & (bk.label == "strong")].groupby("ranks").wall.min()
add("Quantum Gram matrix, MPI ranks\n(20,100 overlap circuits)", s[1], s[2], 2)
j = bk[bk["mode"] == "pair_joblib"].wall.min(); add("Quantum Gram matrix, joblib\nprocess pool", s[1], j, 2)
ex = pd.DataFrame(jl(f"{R}/bench_extract.jsonl"))
e1 = ex[(ex.world == 1) & (ex.threads == 1)].seconds.max(); e2 = ex[ex.world == 2].seconds.max(); et = ex[(ex.world == 1) & (ex.threads == 2)].seconds.max()
add("DenseNet feature extraction,\ndata-parallel ranks", e1, e2, 2); add("DenseNet feature extraction,\nintra-op threads", e1, et, 2)
meta = {d: jl(f"{R}/{d}/run_meta.jsonl")[-1]["wall"] for d in ("scal_sweep_dyn_1", "scal_sweep_dyn_2", "scal_sweep_static_2")}
add("Experiment sweep, MPI static\n(scatter/gather, 12 tasks)", meta["scal_sweep_dyn_1"], meta["scal_sweep_static_2"], 2)
add("Experiment sweep, MPI dynamic\n(non-blocking master-worker)", meta["scal_sweep_dyn_1"], meta["scal_sweep_dyn_2"], 2)
pc = jl(f"{R}/bench_pca.jsonl"); add("PCA (threaded BLAS/LAPACK)", pc[0]["seconds"], pc[1]["seconds"], 2)
T = pd.DataFrame(rows)
w = bk[(bk["mode"] == "pair_mpi") & (bk.label == "weak")].set_index("ranks")
weak_eff = w.wall[1] / w.wall[2]
T.assign(component=T.component.str.replace("\n", " ")).round(4).to_csv(f"{R}/scaling_summary.csv", index=False)
print(T.assign(component=T.component.str.replace("\n", " "))[["component", "t1_s", "tp_s", "speedup", "efficiency", "amdahl_serial_fraction"]].round(3).to_string())
print(f"weak scaling (Gram, entries/rank fixed): T1={w.wall[1]:.1f}s n={w.n[1]}  T2={w.wall[2]:.1f}s n={w.n[2]}  efficiency={weak_eff:.3f}")

big = bk[(bk["mode"] == "states") & (bk.label == "large")]
items = [("PennyLane default.qubit,\none circuit per entry", bk[(bk.device == "default.qubit") & (bk["mode"] == "pair_mpi")].entries_per_s.max()),
         ("PennyLane lightning.qubit,\none circuit per entry, 1 rank", bk[(bk["mode"] == "pair_mpi") & (bk.label == "strong") & (bk.ranks == 1)].entries_per_s.max()),
         ("same, 2 MPI ranks", bk[(bk["mode"] == "pair_mpi") & (bk.label == "strong") & (bk.ranks == 2)].entries_per_s.max()),
         ("Cached statevectors + BLAS\noverlap, 1 thread", big[big.threads == 1].entries_per_s.max()),
         ("same, 2 threads", big[big.threads == 2].entries_per_s.max())]
json.dump(dict(items=[(x.replace("\n", " "), float(v)) for x, v in items], weak=dict(t1=float(w.wall[1]), n1=int(w.n[1]), t2=float(w.wall[2]), n2=int(w.n[2]), efficiency=float(weak_eff))),
          open(f"{R}/scaling_extra.json", "w"), indent=1)


def panel_speedup(ax):
    y = np.arange(len(T))[::-1]
    ax.barh(y, T.speedup, height=0.55, color=BLUE)
    ax.axvline(2, color=INK, lw=0.9, ls=(0, (4, 3))); ax.text(2, len(T) - 0.45, "ideal (2×)", ha="center", fontsize=8, color=MUTED)
    for yi, r in zip(y, T.itertuples()):
        ax.text(2.07, yi, f"{r.speedup:.2f}×  ({r.efficiency:.0%})", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(T.component, fontsize=8); ax.set_xlim(0, 2.75); ax.set_xlabel("measured speedup on 2 workers (efficiency)")
    ax.set_title("Strong scaling, 1 → 2 workers (measured)", loc="left", fontsize=10, color=INK); ax.tick_params(axis="y", length=0)


def panel_amdahl(ax):
    p = np.array([1, 2, 4, 8, 16, 32, 64])
    ax.plot(p, p, color=INK, lw=0.9, ls=(0, (4, 3))); ax.text(20, 26, "ideal", fontsize=8, color=MUTED, rotation=40)
    sel = [(0, "Gram matrix (MPI)", BLUE, "o", "-"), (2, "Feature extraction (ranks)", "#eb6834", "s", "--"), (4, "Sweep (static)", "#1baf7a", "^", ":")]
    for i, lab, c, mk, ls in sel:
        f = T.amdahl_serial_fraction[i]; S = 1 / (f + (1 - f) / p)
        ax.plot(p, S, color=c, lw=1.8, ls=ls, marker=mk, ms=4, mec=BG, mew=0.6, label=f"{lab}: serial fraction {f:.1%}")
        ax.plot([2], [T.speedup[i]], marker=mk, ms=9, color=c, mec=INK, mew=1.1, ls="none")
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2); ax.set_xticks(p); ax.set_xticklabels(p); ax.set_yticks(p); ax.set_yticklabels(p)
    ax.grid(True, color=GRID, lw=0.6); ax.set_xlabel("ranks"); ax.set_ylabel("speedup")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.set_title("Amdahl projection from the 2-worker point\n(outlined marker = measured; curve = model, not data)", loc="left", fontsize=10, color=INK)


def panel_algo(ax):
    y = np.arange(len(items))[::-1]; v = [x[1] for x in items]
    ax.barh(y, v, height=0.55, color=BLUE); ax.set_xscale("log"); ax.set_xlim(10, max(v) * 30)
    for yi, val in zip(y, v):
        ax.text(val * 1.25, yi, f"{val:,.0f}/s", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([x[0] for x in items], fontsize=8); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Gram entries per second, 8 qubits (log scale)")
    ax.set_title("Algorithm beats parallelism for exact simulation", loc="left", fontsize=10, color=INK)


fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.15, 1, 1.15]))
panel_speedup(axs[0]); panel_amdahl(axs[1]); panel_algo(axs[2])
fig.suptitle("Initial scaling study — 2-core development VM (cluster runs replace panels 1–2)", x=0.01, ha="left", fontsize=11.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("../figs/scaling_initial.png", dpi=170); plt.close(fig)
for name, fn, size in (("scaling_speedup", panel_speedup, (7.4, 4.4)), ("scaling_amdahl", panel_amdahl, (5.6, 5.0)), ("scaling_algorithm", panel_algo, (7.4, 4.0))):
    fig, ax = plt.subplots(figsize=size); fn(ax); fig.tight_layout(); fig.savefig(f"../figs/{name}.png", dpi=200); plt.close(fig)
