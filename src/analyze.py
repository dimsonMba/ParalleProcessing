"""Tables and figures from sweep JSONL files.  python analyze.py --cond pneumothorax effusion"""
import argparse, glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--cond", nargs="+", default=["pneumothorax"]); ap.add_argument("--res", default="../results"); ap.add_argument("--figs", default="../figs")
ap.add_argument("--data", default="../data", help="folder with pool_info.json")
ap.add_argument("--sweep", default=None, help="one sweep folder holding every condition (cluster runs), e.g. ../results/sweep_full")
a = ap.parse_args()

# validated categorical order (dataviz reference palette); identity also carried by marker + dash
STYLE = {"logreg": ("#2a78d6", "o", "-", "Logistic regression"), "svm_rbf": ("#eb6834", "o", "-", "RBF-SVM"),
         "mlp": ("#1baf7a", "o", "-", "MLP"), "qsvm_z": ("#eda100", "s", "--", "QSVM (Z map)"),
         "qsvm_zz": ("#e87ba4", "s", "--", "QSVM (ZZ map)"), "vqc_z": ("#008300", "^", ":", "VQC (Z map)"),
         "vqc_zz": ("#4a3aa7", "^", ":", "VQC (ZZ map)")}
REFS = {"dl_transfer": ("#0b0b0b", "D", "-", "Deep learning: DenseNet features (1,024-d) + NN head"),
        "dl_cnn": ("#6d6c68", "v", "-.", "Deep learning: CNN trained end-to-end on images"),
        "logreg_pca64": ("#a3a29d", "x", (0, (1, 2)), "Logistic regression, 64 PCs")}
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.titlecolor": INK})
METRICS = ["auprc", "auroc", "recall", "f1", "brier", "ece"]
info = json.load(open(f"{a.data}/pool_info.json"))


def load(cond):
    src = f"{a.sweep}/rank_*.jsonl" if a.sweep else f"{a.res}/sweep_{cond}/rank_*.jsonl"
    rows = [json.loads(l) for p in glob.glob(src) for l in open(p) if l.strip()]
    rows = [r for r in rows if r.get("cond", cond) == cond]
    if not rows:
        raise SystemExit(f"no results for {cond} in {src}")
    return pd.DataFrame(rows).drop_duplicates(["task", "model"])


def series(df, m, metric, d=None):
    sub = df[df.model == m] if d is None else df[(df.model == m) & (df.d == d)]
    return sub.groupby("n_pos")[metric].agg(["mean", "std", "count"])


def perf_fig(df, cond, metric="auprc"):
    ds = sorted(df[~df.model.isin(REFS)].d.unique())
    fig, axs = plt.subplots(1, len(ds), figsize=(4.3 * len(ds), 4.0), sharey=True)
    prev = df.attrs["prev"]
    for ax, d in zip(axs, ds):
        for k, (m, (c, mk, ls, lab)) in enumerate(STYLE.items()):
            g = series(df, m, metric, d); x = np.arange(len(g)) + (k - 3) * 0.06
            ax.errorbar(x, g["mean"], yerr=g["std"] / np.sqrt(g["count"]), color=c, marker=mk, ls=ls, lw=1.6, ms=5,
                        capsize=0, elinewidth=1, label=lab, mec=BG, mew=0.8)
        for m, (c, mk, ls, lab) in REFS.items():
            g = series(df, m, metric)
            if len(g):
                ax.plot(np.arange(len(g)), g["mean"].values, color=c, lw=1.3, ls=ls, marker=mk, ms=4, label=lab)
        if metric == "auprc":
            ax.axhline(prev, color=MUTED, lw=0.8, ls=(0, (1, 3)))
            ax.text(4, prev, "chance (prevalence)", ha="right", va="bottom", fontsize=7.5, color=MUTED)
        n_pos = sorted(df.n_pos.unique())
        ax.set_xticks(np.arange(len(n_pos))); ax.set_xticklabels(n_pos)
        ax.set_title(f"{d} qubits / {d} PCA features", fontsize=10, loc="left"); ax.set_xlabel("positive training cases")
    axs[0].set_ylabel(f"test {metric.upper()} (mean ± s.e. over seeds)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"{cond.capitalize()}: quantum vs classical vs deep learning (NIH ChestX-ray14 @28 px, {df.seed.nunique()} seeds)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.14, 1, 0.95)); fig.savefig(f"{a.figs}/perf_{metric}_{cond}.png", dpi=170); plt.close(fig)


def headline_fig(df, cond, metric="auprc"):
    """One panel for the deck: the best of each family, 8 qubits."""
    sel = [("svm_rbf", "Classical ML (RBF-SVM, 8 features)", "#eb6834", "o", "-"),
           ("qsvm_z", "Quantum kernel SVM (8 qubits)", "#eda100", "s", "--"),
           ("vqc_z", "Variational quantum classifier (8 qubits)", "#008300", "^", ":"),
           ("dl_transfer", "Deep learning: pretrained DenseNet + NN head", "#0b0b0b", "D", "-"),
           ("dl_cnn", "Deep learning: CNN trained from scratch", "#6d6c68", "v", "-.")]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    n_pos = sorted(df.n_pos.unique())
    for k, (m, lab, c, mk, ls) in enumerate(sel):
        g = series(df, m, metric, 8 if m in STYLE else None); x = np.arange(len(g)) + (k - 2) * 0.05
        ax.errorbar(x, g["mean"], yerr=g["std"] / np.sqrt(g["count"]), color=c, marker=mk, ls=ls, lw=2, ms=6, elinewidth=1,
                    label=lab, mec=BG, mew=0.8)
    ax.axhline(df.attrs["prev"], color=MUTED, lw=0.8, ls=(0, (1, 3)))
    ax.text(len(n_pos) - 1, df.attrs["prev"], "chance", ha="right", va="bottom", fontsize=8, color=MUTED)
    ax.set_xticks(np.arange(len(n_pos))); ax.set_xticklabels(n_pos)
    ax.set_xlabel("positive training cases (plus 1,000 negatives)"); ax.set_ylabel(f"test {metric.upper()} (mean ± s.e.)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{a.figs}/headline_{metric}_{cond}.png", dpi=200); plt.close(fig)


def paired(df, cond, base="svm_rbf", metric="auprc"):
    piv = df[~df.model.isin(REFS)].pivot_table(index=["n_pos", "d", "seed"], columns="model", values=metric)
    rows = []
    rng = np.random.default_rng(0)
    for q in ["qsvm_z", "qsvm_zz", "vqc_z", "vqc_zz"]:
        for b in ["logreg", "svm_rbf", "mlp"]:
            diff = (piv[q] - piv[b]).dropna()
            for (n, d), v in diff.groupby(level=["n_pos", "d"]):
                v = v.values; boot = rng.choice(v, (4000, len(v))).mean(1)
                try:
                    p = wilcoxon(v).pvalue
                except ValueError:
                    p = np.nan
                rows.append(dict(cond=cond, quantum=q, baseline=b, n_pos=n, d=d, n_seeds=len(v), mean_diff=v.mean(),
                                 ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), wilcoxon_p=p, wins=int((v > 0).sum())))
    # quantum vs deep learning (8 qubits vs the once-per-sample DL models, same samples)
    dl = df[df.model.isin(["dl_transfer", "dl_cnn"])].pivot_table(index=["n_pos", "seed"], columns="model", values=metric)
    q8 = df[(df.d == 8) & df.model.isin(["qsvm_z", "qsvm_zz", "vqc_z", "vqc_zz"])].pivot_table(index=["n_pos", "seed"], columns="model", values=metric)
    J = q8.join(dl, how="inner")
    for q in q8.columns:
        for b in dl.columns:
            for n, v in (J[q] - J[b]).dropna().groupby(level="n_pos"):
                v = v.values; boot = rng.choice(v, (4000, len(v))).mean(1)
                try:
                    p = wilcoxon(v).pvalue
                except ValueError:
                    p = np.nan
                rows.append(dict(cond=cond, quantum=q, baseline=b, n_pos=n, d=8, n_seeds=len(v), mean_diff=v.mean(),
                                 ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), wilcoxon_p=p, wins=int((v > 0).sum())))
    P = pd.DataFrame(rows); P.to_csv(f"{a.res}/paired_{metric}_{cond}.csv", index=False)
    ds = sorted(P[P.baseline == base].d.unique()); fig, axs = plt.subplots(1, len(ds), figsize=(4.1 * len(ds), 3.6), sharey=True)
    for ax, d in zip(axs, ds):
        for k, q in enumerate(["qsvm_z", "qsvm_zz", "vqc_z", "vqc_zz"]):
            g = P[(P.d == d) & (P.quantum == q) & (P.baseline == base)].sort_values("n_pos")
            c, mk, ls, lab = STYLE[q]; x = np.arange(len(g)) + (k - 1.5) * 0.14
            ax.errorbar(x, g.mean_diff, yerr=[g.mean_diff - g.ci_lo, g.ci_hi - g.mean_diff], color=c, marker=mk, ls="none", ms=6,
                        elinewidth=1.4, label=lab, mec=BG, mew=0.8)
        ax.axhline(0, color=INK, lw=0.9); ax.set_xticks(np.arange(len(g))); ax.set_xticklabels(g.n_pos)
        ax.set_title(f"{d} qubits", fontsize=10, loc="left"); ax.set_xlabel("positive training cases")
    axs[0].set_ylabel(f"paired Δ{metric.upper()} vs {STYLE[base][3]}\n(same sample; mean, 95% bootstrap CI)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"{cond.capitalize()}: quantum minus {STYLE[base][3]} — above zero would be a quantum benefit", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94)); fig.savefig(f"{a.figs}/paired_{metric}_{cond}.png", dpi=170); plt.close(fig)
    return P


def runtime_fig(df, cond):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    items = [(m, STYLE[m], 8) for m in STYLE] + [(m, REFS[m], None) for m in ("dl_transfer", "dl_cnn")]
    for m, (c, mk, ls, lab), d in items:
        sub = df[(df.model == m) & ((df.d == d) if d else True)]
        g = sub.groupby("n_train").t_fit.mean()
        ax.plot(g.index, g.values, color=c, marker=mk, ls=ls, lw=1.6, ms=5, label=lab, mec=BG, mew=0.8)
        if m != "vqc_zz":
            ax.text(g.index[-1] + 8, g.values[-1], "VQC (Z and ZZ maps)" if m == "vqc_z" else lab.replace("Deep learning: ", "DL: "),
                    fontsize=7.5, color=MUTED, va="center")
    ax.set_yscale("log"); ax.set_xlim(right=df.n_train.max() + 330)
    ax.set_xlabel("training-sample size (positives + 1,000 negatives)"); ax.set_ylabel("seconds per model (tune + calibrate + fit), 1 CPU core")
    ax.set_title(f"Runtime per model (quantum at 8 qubits, exact simulation; {cond})", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{a.figs}/runtime_{cond}.png", dpi=170); plt.close(fig)


for cond in a.cond:
    df = load(cond)
    df.attrs["prev"] = info["test_pos"][cond] / info["n_test"]
    agg = df.groupby(["cond", "model", "d", "n_pos"])[METRICS + ["t_fit"]].agg(["mean", "std"]).round(4)
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]; agg["n_seeds"] = df.groupby(["cond", "model", "d", "n_pos"]).seed.nunique()
    agg.reset_index().to_csv(f"{a.res}/summary_{cond}.csv", index=False)
    for met in ("auprc", "auroc"):
        perf_fig(df, cond, met); headline_fig(df, cond, met)
    P = paired(df, cond); runtime_fig(df, cond)
    t = agg.reset_index(); t = t[(t.d == 8) | t.model.isin(REFS)].pivot_table(index="model", columns="n_pos", values="auprc_mean")
    print(f"\n== {cond}: tasks={df.task.nunique()} seeds={df.seed.nunique()} test prevalence={df.attrs['prev']:.3f}\nAUPRC mean, 8 qubits (+ references)\n", t.round(3).to_string())
    for b in ["logreg", "svm_rbf", "mlp", "dl_transfer", "dl_cnn"]:
        g = P[P.baseline == b]
        print(f"paired quantum vs {b}: cells={len(g)} CI>0={int((g.ci_lo > 0).sum())} CI<0={int((g.ci_hi < 0).sum())} "
              f"diff range [{g.mean_diff.min():.4f}, {g.mean_diff.max():.4f}]")
