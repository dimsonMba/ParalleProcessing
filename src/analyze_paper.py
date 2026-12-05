"""Paper tables (LaTeX), figures (PDF) and quoted numbers from the cluster runs.

    python src/analyze_paper.py --res results --logs logs --out paper

Inputs (one folder of rank_*.jsonl per sweep, written by sweep.py):
  sweep_v2               main benchmark: 28 px ChestMNIST features, v2 tuning grids (ACES)
  sweep_nih224           the same benchmark on full-resolution NIH images (224 px, ACES)
  sweep_phase2_regional  lung-zone and left-right designs with matched classical controls (224 px, ACES)
  sweep_full             Phase 1: 28 px, v1 grids (Babbage); kept for the grid-sensitivity comparison
plus the ACES scaling study (bench_kernel_aces.jsonl, aces_scal_sweep_P), the Babbage one (cluster_scaling.csv), kernel_concentration*.json and
the extraction logs (PCA explained variance).

Primary comparison (pre-specified): each quantum model minus the best classical model on the same features,
paired by training sample (finding, positives, seed, qubits). "Best classical" is the classical model with
the highest mean test AUPRC in that cell, which favours the classical side. Equivalence margin: 0.02 AUPRC
(TOST). Multiplicity: Holm across every test in a family. Secondary: a two-level bootstrap that resamples
both seeds and test images from the saved per-image scores, so the intervals include test-set sampling.
"""
from __future__ import annotations

import argparse, glob, json, re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import stats

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="results"); ap.add_argument("--logs", default="logs"); ap.add_argument("--out", default="paper")
ap.add_argument("--margin", type=float, default=0.02)
ap.add_argument("--reps", type=int, default=1000, help="two-level bootstrap replicates (0 skips it)")
a = ap.parse_args()
RES, LOGS, OUT = Path(a.res), Path(a.logs), Path(a.out)
(OUT / "generated").mkdir(parents=True, exist_ok=True); (OUT / "figs").mkdir(parents=True, exist_ok=True)

QM = ["qsvm_z", "qsvm_zz", "vqc_z", "vqc_zz"]
CM = ["logreg", "svm_rbf", "mlp"]
REF = ["logreg_pca64", "linear_probe", "dl_transfer", "dl_cnn"]
NAME = {"logreg": "Logistic regression", "svm_rbf": "RBF-SVM", "mlp": "MLP", "qsvm_z": "QSVM, Z map",
        "qsvm_zz": "QSVM, ZZ map", "vqc_z": "VQC, Z map", "vqc_zz": "VQC, ZZ map",
        "logreg_pca64": "Logistic regression, 64 PCs", "linear_probe": "Logistic regression, 1,024 dims",
        "dl_transfer": "MLP head, 1,024 dims", "dl_cnn": "CNN from scratch",
        "rqk_z_sum": "Zone QSVM, Z, mean", "rqk_zz_sum": "Zone QSVM, ZZ, mean", "rqk_zz_prod": "Zone QSVM, ZZ, product",
        "rrbf_sum": "Zone RBF, mean", "rrbf_prod": "Zone RBF, product", "lrq_z": "Left-right QSVM, Z",
        "lrq_zz": "Left-right QSVM, ZZ", "lrc_rbf": "Left-right RBF", "lrc_cos": "Left-right RBF, cosine symmetry"}
FIND = ["effusion", "atelectasis", "pneumothorax", "edema"]
FNAME = {"effusion": "Effusion", "atelectasis": "Atelectasis", "pneumothorax": "Pneumothorax", "edema": "Edema"}
# validated categorical slots 1-4 (dataviz reference palette); identity also carried by marker + dash
STY = {"qsvm_z": ("#2a78d6", "o", "-"), "qsvm_zz": ("#eb6834", "s", "--"),
       "vqc_z": ("#1baf7a", "^", ":"), "vqc_zz": ("#eda100", "D", "-.")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.4,
                     "legend.frameon": False, "pdf.fonttype": 42})
facts = {}                                                     # numbers quoted in the text -> numbers.tex


def load(name):
    rows = [json.loads(l) for p in glob.glob(str(RES / name / "rank_*.jsonl")) for l in open(p) if l.strip()]
    return pd.DataFrame(rows).drop_duplicates(["task", "model"])


def run_meta(name):
    """The run that did the work (a resubmission that found every task finished has n_tasks 0)."""
    m = [json.loads(l) for l in open(RES / name / "run_meta.jsonl") if l.strip()]
    return [r for r in m if r["n_tasks"] > 0][-1]


def num(s, key):
    m = re.search(rf"{key}['\"]?\s*[:=]\s*(?:np\.float64\()?([\d.eE+-]+)", s)
    return float(m.group(1)) if m else np.nan


# ------------------------------------------------------------------ paired tests
def paired_tests(df, quantum, baselines, seed0=0):
    """For every cell (finding, positives, qubits) and quantum model: Wilcoxon, bootstrap CI and TOST on the
    20 per-seed differences against each baseline. A baseline is a model name or 'best' (the classical model
    in CM with the highest mean AUPRC in that cell)."""
    cell_mean = df[df.model.isin(CM)].groupby(["cond", "n_pos", "d", "model"]).auprc.mean()
    best_c = cell_mean.groupby(level=[0, 1, 2]).idxmax().map(lambda t: t[3]) if len(cell_mean) else None
    piv = df.pivot_table(index=["cond", "n_pos", "d", "seed"], columns="model", values="auprc")
    recs = []
    for (c, n, d), sub in piv.groupby(level=["cond", "n_pos", "d"]):
        for q, base in ((q, b) for q in quantum for b in baselines):
            b = best_c[(c, n, d)] if base == "best" else base
            if q not in sub or b not in sub:
                continue
            v = (sub[q] - sub[b]).dropna().values
            lo, hi = stats.bootstrap_ci(v, seed=seed0 + len(recs))
            recs.append(dict(cond=c, n_pos=n, d=d, quantum=q, baseline=b, family=base, n=len(v), diff=v.mean(),
                             sd=v.std(ddof=1), ci_lo=lo, ci_hi=hi, p=stats.wilcoxon_p(v), p_tost=stats.tost_paired(v, a.margin)))
    P = pd.DataFrame(recs)
    for fam in P.family.unique():
        m = P.family == fam
        P.loc[m, "p_holm"] = stats.holm(P.loc[m, "p"].values)
        P.loc[m, "p_tost_holm"] = stats.holm(P.loc[m, "p_tost"].values)
    return P


def counts(g):
    return dict(better=int(((g.p_holm < .05) & (g["diff"] > 0)).sum()), worse=int(((g.p_holm < .05) & (g["diff"] < 0)).sum()),
                equiv=int((g.p_tost_holm < .05).sum()))


def best_family_facts(df, B, pre=""):
    """Headline numbers of the best-classical family, with a prefix per sweep."""
    c = counts(B)
    f = {f"{pre}nTests": len(B), f"{pre}nBetterHolm": c["better"], f"{pre}nWorseHolm": c["worse"], f"{pre}nEquivHolm": c["equiv"],
         f"{pre}nEquivRaw": int((B.p_tost < .05).sum()), f"{pre}nCIAboveMargin": int((B.ci_lo > a.margin).sum()),
         f"{pre}nCIAboveZero": int((B.ci_lo > 0).sum()), f"{pre}maxDiff": B["diff"].max(), f"{pre}minDiff": B["diff"].min()}
    cell_mean = df[df.model.isin(CM)].groupby(["cond", "n_pos", "d", "model"]).auprc.mean()
    bestq = df[df.model.isin(QM)].groupby(["cond", "n_pos", "d", "model"]).auprc.mean().groupby(level=[0, 1, 2]).max()
    gap = bestq - cell_mean.groupby(level=[0, 1, 2]).max()
    f.update({f"{pre}gapMin": gap.min(), f"{pre}gapMax": gap.max(), f"{pre}gapPos": int((gap > 0).sum()), f"{pre}nCells": len(gap)})
    n_req = B.sd.apply(lambda s: stats.seeds_for_power(s, a.margin))
    f.update({f"{pre}sdMedian": B.sd.median(), f"{pre}seedsMedian": n_req.median(), f"{pre}seedsNinety": n_req.quantile(.9)})
    return f


def paired_rows(B, models):
    out = []
    for q in models:
        g = B[B.quantum == q]; c = counts(g)
        out.append(f"{NAME[q]} & {c['better']} & {c['worse']} & {c['equiv']} & ${g['diff'].min():+.3f}$ to ${g['diff'].max():+.3f}$ \\\\")
    return [l.replace("$-0.000$", "$0.000$").replace("$+0.000$", "$0.000$") for l in out]


# ------------------------------------------------------------------ two-level bootstrap from saved scores
def two_level_bootstrap(name, df, d=8):
    """Quantum minus best classical at d qubits: each replicate resamples the 20 seeds AND the test images
    (the same image resample for every model and seed, since all of them share one test set)."""
    sdir = RES / name / "scores"
    if a.reps == 0 or not sdir.exists():
        return None
    cell_mean = df[df.model.isin(CM) & (df.d == d)].groupby(["cond", "n_pos", "model"]).auprc.mean()
    best_c = cell_mean.groupby(level=[0, 1]).idxmax().map(lambda t: t[2])
    rng = np.random.default_rng(7); recs = []
    for (c, n), b in best_c.items():
        files = sorted(sdir.glob(f"{c}_{n}_*_{d}.npz"))
        if not files:
            continue
        y = np.load(files[0])["y"]
        W = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=a.reps).astype(np.float32)
        W = np.vstack([np.ones((1, len(y)), np.float32), W])               # row 0: the observed test set
        S = rng.integers(0, len(files), (a.reps, len(files)))            # seed resample per replicate
        apq = {q: [] for q in QM + [b]}
        for f in files:
            z = np.load(f)
            assert (z["y"] == y).all(), f"test labels differ in {f}"
            for m in apq:
                apq[m].append(stats.weighted_ap(y, z[m], W))
        A = {m: np.stack(v, 1) for m, v in apq.items()}                    # (1 + reps, seeds)
        for q in QM:
            D = A[q] - A[b]
            boot = np.take_along_axis(D[1:], S, 1).mean(1)
            recs.append(dict(cond=c, n_pos=n, quantum=q, baseline=b, diff=float(D[0].mean()),
                             lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5))))
    return pd.DataFrame(recs)


def bootstrap_facts(T, pre):
    if T is None or not len(T):
        return {}
    return {f"{pre}btCells": len(T), f"{pre}btEquiv": int(((T.lo > -a.margin) & (T.hi < a.margin)).sum()),
            f"{pre}btBetter": int((T.lo > 0).sum()), f"{pre}btWorse": int((T.hi < 0).sum()),
            f"{pre}btAboveMargin": int((T.hi > a.margin).sum()), f"{pre}btWidthMedian": (T.hi - T.lo).median()}


# ------------------------------------------------------------------ tuning-grid edge hits
def edge_rates(df, grid):
    """Share of fits whose chosen setting is the smallest / largest value of its grid."""
    v1 = grid == "v1"
    qs = (0.1, 1.0) if v1 else (0.01, 0.5); gd = (0.3, 3.0) if v1 else (0.03, 10.0); lc = (0.01, 10.0) if v1 else (1e-5, 1e3)
    out = {}
    for m, g in df.groupby("model"):
        p = g.params
        if m.startswith(("qsvm", "rqk", "lrq")):
            s = p.map(lambda x: num(x, "scale")); out[m] = (np.isclose(s, qs[0]).mean(), np.isclose(s, qs[1]).mean())
        elif m == "svm_rbf":
            x = p.map(lambda x: num(x, "gamma")) * g.d; cc = p.map(lambda x: num(x, "C"))
            out[m] = (np.isclose(x, gd[0], rtol=1e-3).mean(), np.isclose(x, gd[1], rtol=1e-3).mean())
            out["svm_rbf_C"] = (np.isclose(cc, 0.1).mean(), np.isclose(cc, 10).mean())
        elif m in ("logreg", "logreg_pca64", "linear_probe"):
            x = p.map(lambda x: num(x, "C")); out[m] = (np.isclose(x, lc[0], rtol=1e-3).mean(), np.isclose(x, lc[1], rtol=1e-3).mean())
        elif m.startswith("vqc") and not v1:
            x = p.map(lambda x: num(x, "scale")); out[m] = ((x == 0.05).mean(), (x == 0.5).mean())
    return out


# ------------------------------------------------------------------ AUPRC tables
def auprc_table(df, path):
    mean = df.groupby(["cond", "model", "d", "n_pos"]).auprc.mean()
    def cell(c, m, n):
        d = 8 if m in QM + CM else df[df.model == m].d.min()
        return mean.get((c, m, d, n), np.nan)
    lines = []
    for grp in (CM, QM, [m for m in REF if m in df.model.unique()]):
        for m in grp:
            vals = []
            for c in FIND:
                for n in (25, 100, 500):
                    mu = cell(c, m, n); top = max(cell(c, mm, n) for mm in df.model.unique() if mm in CM + QM + REF)
                    vals.append(f"\\textbf{{{mu:.3f}}}" if np.isclose(mu, top) else f"{mu:.3f}")
            lines.append(f"{NAME[m]} & " + " & ".join(vals) + " \\\\")
        lines.append("\\midrule")
    path.write_text("\n".join(lines[:-1]) + "\n")
    return mean


def prevalence(name, pre):
    """Test prevalence and positives per finding, from the labels saved with the scores."""
    f = {}
    for c in FIND:
        p = sorted((RES / name / "scores").glob(f"{c}_*.npz"))
        if p:
            y = np.load(p[0])["y"]; f[f"{pre}prev{FNAME[c]}"] = y.mean(); f[f"{pre}testPos{FNAME[c]}"] = int(y.sum())
    return f


def explained_var(job_glob):
    """PCA explained variance at 4, 6, 8 and all kept components, from an extraction log."""
    out = {}
    for p in sorted(glob.glob(str(LOGS / job_glob))):
        for l in open(p):
            if l.startswith("{") and '"explained_var"' in l:
                r = json.loads(l); out[r["mode"]] = r["explained_var"]
    return out


# ================================================================== main benchmark: 28 px, v2 grids
df = load("sweep_v2")
P = paired_tests(df[df.model.isin(QM + CM)], QM, ["best", "svm_rbf"])
P.to_csv(OUT / "generated" / "paired_vs_classical.csv", index=False)
B = P[P.family == "best"]; S = P[P.family == "svm_rbf"]
facts.update(best_family_facts(df, B))
facts.update(svmBetterRaw=int(((S.p < .05) & (S["diff"] > 0)).sum()), svmWorseRaw=int(((S.p < .05) & (S["diff"] < 0)).sum()),
             svmBetterHolm=counts(S)["better"], svmWorseHolm=counts(S)["worse"])
for q in QM:
    c = counts(B[B.quantum == q]); k = q.replace("_", "").replace("qsvm", "QSVM").replace("vqc", "VQC").replace("zz", "ZZ").replace("z", "Z")
    facts.update({f"equiv{k}": c["equiv"], f"worse{k}": c["worse"]})
mean = auprc_table(df, OUT / "generated" / "tab_auprc_all.tex")
facts.update(prevalence("sweep_v2", ""))
mm = df.groupby("model").auprc.mean()
facts.update(meanQSVMzz=mm["qsvm_zz"], meanQSVMz=mm["qsvm_z"], meanSVM=mm["svm_rbf"], meanProbe=mm["linear_probe"])

# reference models at 500 positives
dl = {c: {m: mean.loc[(c, m, 8 if m in QM + CM else 4, 500)] for m in CM + QM + REF} for c in FIND}
facts.update(cnnBestCount=sum(int(dl[c]["dl_cnn"] >= max(dl[c].values()) - 1e-9) for c in FIND),
             probeBestCount=sum(int(dl[c]["linear_probe"] >= max(dl[c].values()) - 1e-9) for c in FIND),
             effLogregSixtyFour=dl["effusion"]["logreg_pca64"], effCNN=dl["effusion"]["dl_cnn"], effProbe=dl["effusion"]["linear_probe"],
             transferBelowLinear=sum(int(dl[c]["dl_transfer"] < dl[c]["logreg_pca64"]) for c in FIND))

# grid edges: v2 now, v1 (Phase 1) for comparison
e2, e1 = edge_rates(df, "v2"), edge_rates(load("sweep_full"), "v1")
facts.update(zzSmallestScale=e2["qsvm_zz"][0], zSmallestScale=e2["qsvm_z"][0], zLargestScale=e2["qsvm_z"][1],
             rbfGammaEdge=sum(e2["svm_rbf"]), rbfCLow=e2["svm_rbf_C"][0], logregCEdge=sum(e2["logreg"]),
             vqczzSmallestScale=e2["vqc_zz"][0], vqczSmallestScale=e2["vqc_z"][0],
             vOnezzSmallestScale=e1["qsvm_zz"][0], vOnezSmallestScale=e1["qsvm_z"][0],
             vOnerbfGammaEdge=sum(e1["svm_rbf"]), vOnelogregCEdge=sum(e1["logreg"]))

# Phase 1 (v1 grids) against v2 on the same 28 px features
d1 = load("sweep_full")
P1 = paired_tests(d1[d1.model.isin(QM + CM)], QM, ["best"], seed0=10_000)
c1 = counts(P1); m1 = d1.groupby("model").auprc.mean()
facts.update(vOnenWorseHolm=c1["worse"], vOnenEquivHolm=c1["equiv"], vOnenBetterHolm=c1["better"],
             vOnemeanQSVMzz=m1["qsvm_zz"], vOnemeanQSVMz=m1["qsvm_z"], vOnemeanSVM=m1["svm_rbf"])
bt = two_level_bootstrap("sweep_v2", df)
facts.update(bootstrap_facts(bt, ""))

# runtime (8 qubits, one core, tuning and calibration included)
rt8 = df[df.d == 8].groupby("model").t_fit.mean()
facts.update(rtVQCzEight=rt8["vqc_z"], rtQSVMzEight=rt8["qsvm_z"], rtQSVMzzEight=rt8["qsvm_zz"], rtSVMEight=rt8["svm_rbf"])
ev28 = explained_var("qcxr-extract-cpu-2460069.out").get("flat")
facts.update(explVarEight=ev28[2], explVarSixtyFour=ev28[3])

# ================================================================== full resolution: 224 px
dh = load("sweep_nih224")
Ph = paired_tests(dh[dh.model.isin(QM + CM)], QM, ["best"], seed0=20_000)
Ph.to_csv(OUT / "generated" / "paired_vs_classical_224.csv", index=False)
facts.update(best_family_facts(dh, Ph, "hr"))
meanh = auprc_table(dh, OUT / "generated" / "tab_auprc_224.tex")
facts.update(prevalence("sweep_nih224", "hr"))
mh = dh.groupby("model").auprc.mean()
facts.update(hrmeanQSVMzz=mh["qsvm_zz"], hrmeanQSVMz=mh["qsvm_z"], hrmeanSVM=mh["svm_rbf"], hrmeanProbe=mh["linear_probe"],
             hrmeanCNN=mh["dl_cnn"])
dlh = {c: {m: meanh.loc[(c, m, 8 if m in QM + CM else 4, 500)] for m in CM + QM + REF} for c in FIND}
facts.update(hrprobeBestCount=sum(int(dlh[c]["linear_probe"] >= max(dlh[c].values()) - 1e-9) for c in FIND),
             hrcnnBestCount=sum(int(dlh[c]["dl_cnn"] >= max(dlh[c].values()) - 1e-9) for c in FIND))
# The two test sets come from different populations (ChestMNIST's test split vs the official NIH test list,
# which has a higher prevalence of every finding), so AUPRC is not comparable across resolutions. AUROC does
# not depend on prevalence; report the best classical 8-feature AUROC per finding at 500 positives for both.
for pre, D in (("", df), ("hr", dh)):
    au = D[D.model.isin(CM) & (D.d == 8) & (D.n_pos == 500)].groupby(["cond", "model"]).auroc.mean().groupby(level=0).max()
    facts.update({f"{pre}auroc{FNAME[c]}": au[c] for c in FIND})
eh = edge_rates(dh, "v2")
facts.update(hrzzSmallestScale=eh["qsvm_zz"][0], hrvqczzSmallestScale=eh["vqc_zz"][0], hrrbfCLow=eh["svm_rbf_C"][0])
bth = two_level_bootstrap("sweep_nih224", dh)
facts.update(bootstrap_facts(bth, "hr"))
ev224 = explained_var("qcxr-extract-cpu-2462397.out")
facts.update(hrexplVarEight=ev224["flat"][2], zoneExplVarEight=ev224["zones"][2], zoneExplVarSixteen=ev224["zones"][3],
             halfExplVarEight=ev224["halves"][2], halfExplVarSixteen=ev224["halves"][3])

lines = ["\\multicolumn{5}{l}{\\emph{$28\\times28$ images}} \\\\"] + paired_rows(B, QM)
lines += ["\\midrule", "\\multicolumn{5}{l}{\\emph{$224\\times224$ images}} \\\\"] + paired_rows(Ph, QM)
(OUT / "generated" / "tab_paired.tex").write_text("\n".join(lines) + "\n")

# ================================================================== same-image resolution check
# sweep_nih224_28: the 224 px NIH images shrunk to 28 px (8x8 area means), same split, labels, encoder and
# protocol, so every fit pairs with its 224 px twin on the same test images. Skipped until the sweep exists.
if (RES / "sweep_nih224_28").exists():
    import same_image
    ds = load("sweep_nih224_28")
    SJ = same_image.pair(dh, ds)
    SC = same_image.cells(SJ)
    SCp = same_image.cells(SJ, "dAUPRC")
    SC.to_csv(OUT / "generated" / "same_image_cells.csv", index=False)
    (OUT / "generated" / "tab_same_image.tex").write_text(
        "\n".join(same_image.table_lines(SJ, SC, CM + QM + REF, FIND, NAME, with_total=False)) + "\n")
    au = ds[ds.model.isin(CM) & (ds.d == 8) & (ds.n_pos == 500)].groupby(["cond", "model"]).auroc.mean().groupby(level=0).max()
    pm = SJ[SJ.model.isin(CM + QM)]
    facts.update({f"sameauroc{FNAME[c]}": au[c] for c in FIND})
    facts.update({f"sameDelta{FNAME[c]}": pm[pm.cond == c].dAUROC.mean() for c in FIND})
    facts.update({f"sameDeltaProbe{FNAME[c]}": SJ[(SJ.model == "linear_probe") & (SJ.cond == c)].dAUROC.mean() for c in FIND})
    facts.update({f"sameDropCNN{FNAME[c]}": -SJ[(SJ.model == "dl_cnn") & (SJ.cond == c)].dAUROC.mean() for c in FIND})
    facts.update(sameFits=len(SJ), sameFitsExpected=len(dh), sameCells=len(SC), sameHigher=int((SC.sig > 0).sum()),
                 sameLower=int((SC.sig < 0).sum()), sameDeltaMean=pm.dAUROC.mean(),
                 sameHigherAuprc=int((SCp.sig > 0).sum()), sameLowerAuprc=int((SCp.sig < 0).sum()),
                 sameDeltaAuprcMean=pm.dAUPRC.mean(), sameFeatHigher=int((SC[SC.model.isin(CM + QM)].sig > 0).sum()),
                 sameFeatLower=int((SC[SC.model.isin(CM + QM)].sig < 0).sum()), sameFeatCells=int(SC.model.isin(CM + QM).sum()))
    Ps = paired_tests(ds[ds.model.isin(QM + CM)], QM, ["best"], seed0=40_000)   # quantum vs classical at 28 px, same images
    Ps.to_csv(OUT / "generated" / "paired_vs_classical_224to28.csv", index=False)
    facts.update(best_family_facts(ds, Ps, "sm"))
    if len(SJ) < len(dh):
        print(f"WARNING same-image sweep incomplete: {len(SJ)} of {len(dh)} fits paired")

# ================================================================== v3 grids (wider SVM C, smaller VQC scales)
# sweep_v3 / sweep_nih224_v3 rerun only the models whose grids changed; the rest come from the v2 run, which
# drew the same training samples (they depend only on finding, positives and seed).
V3M = ["svm_rbf", "qsvm_z", "qsvm_zz", "vqc_z", "vqc_zz"]


def grid_edges(D, pre, c_grid, vqc_grid):
    """Share of fits at each end of the shared SVM C grid and of the VQC scale grid."""
    f = {}
    for m, tag in (("qsvm_zz", "qzz"), ("qsvm_z", "qz"), ("svm_rbf", "rbf")):
        c = D[D.model == m].params.map(lambda x: num(x, "C"))
        f[f"{pre}{tag}CbotEdge"] = np.isclose(c, c_grid[0]).mean(); f[f"{pre}{tag}CtopEdge"] = np.isclose(c, c_grid[1]).mean()
    for m, tag in (("vqc_zz", "vqczz"), ("vqc_z", "vqcz")):
        x = D[D.model == m].params.map(lambda x: num(x, "scale"))
        f[f"{pre}{tag}LowEdge"] = np.isclose(x, vqc_grid[0]).mean(); f[f"{pre}{tag}HighEdge"] = np.isclose(x, vqc_grid[1]).mean()
    return f


for base, name, pre, seed0 in ((df, "sweep_v3", "vThree", 60_000), (dh, "sweep_nih224_v3", "hrvThree", 80_000)):
    if not (RES / name).exists():
        continue
    new = load(name)
    new = new[new.model.isin(V3M)]
    if len(new) < (base.model.isin(V3M)).sum():
        print(f"WARNING {name} incomplete: {len(new)} of {int(base.model.isin(V3M).sum())} fits")
    D3 = pd.concat([base[~base.model.isin(V3M)], new], ignore_index=True)
    P3 = paired_tests(D3[D3.model.isin(QM + CM)], QM, ["best"], seed0=seed0)
    P3.to_csv(OUT / "generated" / f"paired_vs_classical_{name}.csv", index=False)
    facts.update(best_family_facts(D3, P3, pre))
    vtwo = pre.replace("Three", "Two")
    e2, e3 = grid_edges(base, vtwo, (0.1, 10), (0.05, 0.5)), grid_edges(D3, pre, (0.01, 100), (0.01, 0.5))
    facts.update(e2, **e3)
    facts[f"{vtwo}maxEdge"], facts[f"{pre}maxEdge"] = max(e2.values()), max(e3.values())
    m3, m2 = D3.groupby("model").auprc.mean(), base.groupby("model").auprc.mean()
    facts[f"{pre}maxMeanShift"] = float((m3[V3M] - m2[V3M]).abs().max())
    facts.update({f"{pre}mean{t}": m3[m] for m, t in (("qsvm_zz", "QSVMzz"), ("qsvm_z", "QSVMz"), ("svm_rbf", "SVM"), ("vqc_zz", "VQCzz"), ("vqc_z", "VQCz"))})
    facts.update({f"{vtwo}mean{t}": m2[m] for m, t in (("qsvm_zz", "QSVMzz"), ("qsvm_z", "QSVMz"), ("svm_rbf", "SVM"), ("vqc_zz", "VQCzz"), ("vqc_z", "VQCz"))})
    lo3 = P3.groupby("quantum").apply(lambda g: int(((g.p_holm < .05) & (g["diff"] < 0)).sum()))
    facts.update({f"{pre}worse{t}": int(lo3.get(m, 0)) for m, t in (("qsvm_zz", "QSVMzz"), ("qsvm_z", "QSVMz"), ("vqc_zz", "VQCzz"), ("vqc_z", "VQCz"))})

# ================================================================== regional and left-right designs
dr = load("sweep_phase2_regional")
# the regional sweep re-ran svm_rbf and qsvm_zz on the same samples as sweep_nih224: they must agree exactly
chk = dr[dr.model.isin(["svm_rbf", "qsvm_zz"])].merge(dh[["task", "model", "auprc"]], on=["task", "model"], suffixes=("", "_h"))
facts.update(regSameSampleMaxDiff=float((chk.auprc - chk.auprc_h).abs().max()))
PAIRS = [("rqk_z_sum", "rrbf_sum"), ("rqk_zz_sum", "rrbf_sum"), ("rqk_zz_prod", "rrbf_prod"),
         ("lrq_z", "lrc_rbf"), ("lrq_zz", "lrc_rbf")]
FLAT = [("rqk_zz_sum", "qsvm_zz"), ("rrbf_sum", "svm_rbf"), ("lrq_zz", "qsvm_zz")]
def pair_tests(pairs, seed0):
    out = []
    for q, b in pairs:
        T = paired_tests(dr, [q], [b], seed0=seed0 + len(out)); T["family"] = "x"; out.append(T)
    T = pd.concat(out, ignore_index=True)
    T["p_holm"] = stats.holm(T.p.values); T["p_tost_holm"] = stats.holm(T.p_tost.values)
    return T
R1, R2 = pair_tests(PAIRS, 30_000), pair_tests(FLAT, 40_000)
pd.concat([R1.assign(family="control"), R2.assign(family="flat")]).to_csv(OUT / "generated" / "paired_regional.csv", index=False)
lines = []
for T in (R1, R2):
    for q, b in (PAIRS if T is R1 else FLAT):
        g = T[(T.quantum == q) & (T.baseline == b)]; c = counts(g)
        lines.append(f"{NAME[q]} & {NAME[b]} & {c['better']} & {c['worse']} & {c['equiv']} & ${g['diff'].mean():+.3f}$ \\\\")
    lines.append("\\midrule")
(OUT / "generated" / "tab_regional.tex").write_text("\n".join(lines[:-1]).replace("$-0.000$", "$0.000$").replace("$+0.000$", "$0.000$") + "\n")
c1r, c2r = counts(R1), counts(R2)
facts.update(regTests=len(R1), regBetter=c1r["better"], regWorse=c1r["worse"], regEquiv=c1r["equiv"],
             regFlatTests=len(R2), regFlatBetter=c2r["better"], regFlatWorse=c2r["worse"], regFlatEquiv=c2r["equiv"],
             regDiffMin=R1["diff"].min(), regDiffMax=R1["diff"].max())
for q, b in PAIRS + FLAT:
    T = R1 if (q, b) in PAIRS else R2
    g = T[(T.quantum == q) & (T.baseline == b)]
    key = (q + "vs" + b).replace("_", "").replace("rqk", "Rqk").replace("lrq", "Lrq").replace("rrbf", "Rrbf").replace("lrc", "Lrc")
    key = key.replace("qsvm", "Qsvm").replace("svmrbf", "Svm").replace("zz", "ZZ").replace("z", "Z")
    facts[f"d{key}"] = g["diff"].mean()
# best regional quantum design vs the best flat classical model (all three, on the 8 flat PCs)
flat_best = dh[dh.model.isin(CM)].groupby(["cond", "n_pos", "d", "model"]).auprc.mean().groupby(level=[0, 1, 2]).max()
reg_best = dr[dr.model.isin([p[0] for p in PAIRS])].groupby(["cond", "n_pos", "d", "model"]).auprc.mean().groupby(level=[0, 1, 2]).max()
rg = (reg_best - flat_best).dropna()
facts.update(regGapMin=rg.min(), regGapMax=rg.max(), regGapPos=int((rg > 0).sum()), regCells=len(rg))
# ... and against the best of the flat classical models AND the regional classical controls
ctl_best = pd.concat([flat_best, dr[dr.model.isin(["rrbf_sum", "rrbf_prod", "lrc_rbf", "lrc_cos"])]
                      .groupby(["cond", "n_pos", "d", "model"]).auprc.mean().groupby(level=[0, 1, 2]).max()], axis=1).max(1)
rc = (reg_best - ctl_best).dropna()
facts.update(regCtlGapMin=rc.min(), regCtlGapMax=rc.max(), regCtlGapPos=int((rc > 0).sum()))
er = edge_rates(dr, "v2")
facts.update(regzzprodSmallestScale=er["rqk_zz_prod"][0], regzSumLargestScale=er["rqk_z_sum"][1])
# symmetry score on its own: training AP of -s relative to the training prevalence
lr = dr[dr.model == "lrq_zz"].copy(); lr["lift"] = lr.sym_auprc_train / (lr.n_pos / (lr.n_pos + 1000))
facts.update(symLiftMean=lr.lift.mean(), **{f"symLift{FNAME[c]}": lr[lr.cond == c].lift.mean() for c in FIND})
kc2 = json.load(open(RES / "kernel_concentration_phase2.json"))["designs"]
spread = {(m, d): max(r["std"] for r in by.values()) for m, byd in kc2.items() for d, by in byd.items()}
facts.update(regConcMinStd=min(spread.values()), regConcMaxStd=max(spread.values()))

# ================================================================== parallel performance
def meta_facts(name, pre):
    m = run_meta(name); workers = m["ranks"] - 1
    busy = np.array([r["busy"] for r in m["per_rank"] if r["rank"] > 0])
    return {f"{pre}WallMin": m["wall"] / 60, f"{pre}CoreHours": m["sum_busy"] / 3600, f"{pre}Ranks": m["ranks"],
            f"{pre}Tasks": m["n_tasks"], f"{pre}Util": stats.utilization(m["sum_busy"], m["wall"], workers),
            f"{pre}Throughput": m["sum_busy"] / m["wall"], f"{pre}BusyMinMin": busy.min() / 60,
            f"{pre}BusyMaxMin": busy.max() / 60, f"{pre}Hosts": len({r["host"] for r in m["per_rank"]})}
facts.update(meta_facts("sweep_v2", "sweep"), **meta_facts("sweep_nih224", "hrSweep"), **meta_facts("sweep_phase2_regional", "regSweep"),
             **meta_facts("sweep_full", "bab"))
facts.update(nFitsMain=len(df), nFitsHr=len(dh), nFitsReg=len(dr), nFitsAll=len(df) + len(dh) + len(dr))
sc = pd.read_csv(RES / "cluster_scaling.csv")
sc["kf"] = [stats.karp_flatt(sp, p) if lab == "strong" else np.nan for sp, p, lab in zip(sc.speedup, sc.P, sc.label)]
sc.to_csv(OUT / "generated" / "scaling.csv", index=False)
k = sc[(sc.part.str.startswith("Quantum")) & (sc.label == "strong")].set_index("P")
w = sc[(sc.part.str.startswith("Quantum")) & (sc.label == "weak")].set_index("P")
e = sc[sc.part.str.startswith("Experiment")].set_index("P")
facts.update(kernSpeedSixtyFour=k.speedup[64], kernEffSixtyFour=k.efficiency[64], kernSerialOne=k.wall[1] / 60,
             kernSixtyFourSec=k.wall[64], kernKF=k.kf[64], weakEffSixtyFour=w.efficiency[64],
             sweepScaleBest=e.speedup.max(), sweepScaleBestP=int(e.speedup.idxmax()), sweepEffSixtyFour=e.efficiency[64])
# ACES scaling study (one job per P; P = 96 is one full node, P = 192 two)
ab = pd.DataFrame([json.loads(l) for l in open(RES / "bench_kernel_aces.jsonl") if l.strip()])
ab = ab.sort_values("wall").drop_duplicates(["label", "ranks"]).set_index(["label", "ranks"]).sort_index()
ak, aw = ab.loc["strong"], ab.loc["weak"]
perEntry = ak.compute_sum[1] / ak.entries[1]                     # one-rank cost of one overlap circuit
ak = ak.assign(S=ak.wall[1] / ak.wall, E=ak.wall[1] / ak.wall / ak.index,
               kf=[stats.karp_flatt(ak.wall[1] / ak.wall[q], q) for q in ak.index],
               fixed=ak.compute_sum / ak.index - ak.entries / ak.index * perEntry)   # per-rank time beyond the circuits
aw = aw.assign(E=aw.wall[1] / aw.wall, perEntryMs=1000 * aw.compute_sum / aw.entries)
asw = pd.DataFrame([dict(P=q, **run_meta(f"aces_scal_sweep_{q}")) for q in ak.index]).set_index("P")
asw = asw.assign(task=asw.wall - asw.setup)
asw = asw.assign(S=asw.wall[1] / asw.wall, ST=asw.task[1] / asw.task, ET=asw.task[1] / asw.task / asw.index,
                 perTask=asw.sum_busy / asw.n_tasks)
pd.concat([ak.add_prefix("kern_"), aw.add_prefix("weak_"), asw.add_prefix("sweep_")], axis=1).drop(
    columns=["kern_host", "weak_host"], errors="ignore").to_csv(OUT / "generated" / "scaling_aces.csv")
Pmax, Pbest = int(ak.index.max()), int(ak.S.idxmax())
facts.update(acesKernSerialMin=ak.wall[1] / 60, acesKernSpeedSixtyFour=ak.S[64], acesKernEffSixtyFour=ak.E[64],
             acesKernSecSixtyFour=ak.wall[64], acesKernSpeedMax=ak.S[Pmax], acesKernSecMax=ak.wall[Pmax],
             acesKernSpeedNinetySix=ak.S[96], acesKernSecNinetySix=ak.wall[96], acesKernPmax=Pmax,
             acesKernKFSixtyFour=ak.kf[64], acesKernKFMax=ak.kf[Pmax], acesKernOverheadMax=ak.overhead.max(),
             acesKernFixedSixtyFour=ak.fixed[64], acesKernFixedNinetySix=ak.fixed[96], acesKernFixedMax=ak.fixed[Pmax],
             acesKernPerEntryOne=1000 * perEntry, acesKernPerEntryNinetySix=1000 * ak.compute_sum[96] / ak.entries[96],
             acesKernPerEntryMax=1000 * ak.compute_sum[Pmax] / ak.entries[Pmax],
             acesKernPerRankNinetySix=int(ak.entries[96] // 96), acesKernPerRankMax=int(ak.entries[Pmax] // Pmax),
             acesKernPerEntryMinAll=1000 * (ak.compute_sum / ak.entries)[ak.index <= 64].min(),
             acesKernPerEntryMaxSmall=1000 * (ak.compute_sum / ak.entries)[ak.index <= 64].max(),
             acesWeakEffMax=aw.E[Pmax], acesWeakEffMin=aw.E.min(), acesWeakSerialSec=aw.wall[1],
             acesWeakPerEntryMin=aw.perEntryMs.min(), acesWeakPerEntryMax=aw.perEntryMs.max(), acesWeakNMax=int(aw.n[Pmax]), acesWeakPerRank=int(aw.entries[1]),
             acesSweepTasks=int(asw.n_tasks[1]), acesSweepSerialMin=asw.wall[1] / 60,
             acesSweepSpeedMax=asw.S[Pmax], acesSweepTaskSpeedMax=asw.ST[Pmax], acesSweepTaskEffMax=asw.ET[Pmax],
             acesSweepTaskSpeedSixtyFour=asw.ST[64], acesSweepSpeedSixtyFour=asw.S[64],
             acesSweepSetupMin=asw.setup.min(), acesSweepSetupMax=asw.setup.max(),
             acesSweepSetupNinetySix=asw.setup[96], acesSweepSpeedNinetySix=asw.S[96],
             acesSweepPerTaskOne=asw.perTask[1], acesSweepPerTaskMax=asw.perTask.max(),
             circuitRateAces=ak.entries[1] / ak.wall[1], babKernSpeedSixtyFourVsAces=k.speedup[64])
# packing test, run twice (job 2463167: spread then packed; job 2463685: packed, spread, packed)
def pack(name):
    d = pd.DataFrame([json.loads(l) for p in glob.glob(str(RES / name / "rank_*.jsonl")) for l in open(p) if l.strip()])
    return dict(vqc=d[d.model == "vqc_z"].t_fit.mean(), other=d[d.model != "vqc_z"].groupby("model").t_fit.mean().max(),
                hosts=d.host.nunique(), ranks=d["rank"].nunique(), tasks=d.task.nunique())
first = [pack("pack_48"), pack("pack2_96a")]
later = [pack("pack_96"), pack("pack2_48"), pack("pack2_96b")]
facts.update(packColdVqcMin=min(r["vqc"] for r in first), packColdVqcMax=max(r["vqc"] for r in first),
             packWarmVqcMin=min(r["vqc"] for r in later), packWarmVqcMax=max(r["vqc"] for r in later),
             packOtherMax=max(r["other"] for r in first + later), packTasks=int(first[0]["tasks"]),
             packSpreadTwoHosts=int(later[1]["hosts"]), packSpreadTwoRanks=int(later[1]["ranks"]))
lines = []
for q in ak.index:
    lines.append(f"{q} & {ak.wall[q]:.1f} & {ak.S[q]:.1f} & {ak.E[q]:.2f} & {'--' if q == 1 else f'{ak.kf[q]:.3f}'} & "
                 f"{aw.E[q]:.2f} & {asw.wall[q]:.0f} & {asw.ST[q]:.1f} & {asw.ET[q]:.2f} \\\\")
(OUT / "generated" / "tab_scaling.tex").write_text("\n".join(lines) + "\n")
bk = [json.loads(l) for l in open(RES / "bench_kernel_cluster.jsonl") if l.strip()]
facts.update(circuitRate=bk[0]["entries_per_s"], kernMaxErr=max(r["max_err"] for r in bk))
bks = [json.loads(l) for l in open(RES / "bench_kernel.jsonl") if l.strip()]
fast = [r for r in bks if "entries_per_s" in r and r.get("mode", "").startswith(("states", "blas", "cached", "fast"))]
if fast:
    facts["cachedRate"] = max(r["entries_per_s"] for r in fast)

# ================================================================== figure: paired differences, both resolutions
fig, axs = plt.subplots(2, 4, figsize=(7.16, 3.9), sharey=True, sharex=True)
for row, (BB, lab) in enumerate(((B, "$28\\times28$"), (Ph, "$224\\times224$"))):
    npos = sorted(BB.n_pos.unique())
    for ax, c in zip(axs[row], FIND):
        ax.axhspan(-a.margin, a.margin, color="#f0efec", zorder=0, lw=0)
        ax.axhline(0, color=INK, lw=0.7)
        for j, qm in enumerate(QM):
            g = BB[(BB.cond == c) & (BB.d == 8) & (BB.quantum == qm)].sort_values("n_pos")
            x = np.arange(len(g)) + (j - 1.5) * 0.15; col, mk, ls = STY[qm]
            ax.errorbar(x, g["diff"], yerr=[g["diff"] - g.ci_lo, g.ci_hi - g["diff"]], color=col, marker=mk, ls="none",
                        ms=3.6, elinewidth=0.9, mec="white", mew=0.5, label=NAME[qm])
        ax.set_xticks(range(len(npos))); ax.set_xticklabels(npos)
        ax.set_title(f"{FNAME[c]}, {lab}", fontsize=8, loc="left")
        if row == 1:
            ax.set_xlabel("positive training cases")
    axs[row][0].set_ylabel("$\\Delta$AUPRC vs best classical")
axs[0][0].text(4.4, a.margin, f"$\\pm${a.margin}", fontsize=6.5, color=MUTED, ha="right", va="bottom")
h, lab = axs[0][0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "figs" / "paired_delta.pdf"); plt.close(fig)

# ================================================================== figure: scaling (ACES study, Babbage Gram matrix for reference)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 2.1))
Ps = ak.index.values
a1.plot(Ps, Ps, color=MUTED, lw=0.8, ls=(0, (2, 2)), label="ideal")
a1.plot(Ps, ak.S, color=STY["qsvm_z"][0], marker="o", ms=3.5, label="Gram matrix")
a1.plot(Ps, asw.ST, color=STY["qsvm_zz"][0], marker="s", ls="--", ms=3.5, label="sweep")
a1.set_xscale("log", base=2); a1.set_yscale("log", base=2); a1.set_xlabel("MPI ranks"); a1.set_ylabel("speedup")
a1.set_title("Strong scaling", fontsize=8, loc="left"); a1.legend(fontsize=5.4, loc="upper left", handlelength=1.6); a1.set_ylim(0.8, 400)
TK = [1, 4, 16, 64, 192]
a1.set_xticks(TK); a1.set_xticklabels(TK); a1.set_yticks([1, 4, 16, 64]); a1.set_yticklabels([1, 4, 16, 64]); a1.minorticks_off()
a2.plot(Ps, ak.E, color=STY["qsvm_z"][0], marker="o", ms=3.5, label="strong")
a2.plot(Ps, aw.E, color=STY["vqc_z"][0], marker="^", ls=":", ms=3.5, label="weak")
a2.axvline(96, color=MUTED, lw=0.6, ls=(0, (1, 2)))
a2.text(90, 0.04, "one full node", fontsize=5.5, color=MUTED, ha="right", va="bottom")
a2.set_xscale("log", base=2); a2.set_ylim(0, 1.05); a2.set_xlabel("MPI ranks"); a2.set_ylabel("efficiency")
a2.set_xticks(TK); a2.set_xticklabels(TK); a2.minorticks_off()
a2.set_title("Gram matrix", fontsize=8, loc="left"); a2.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0, 0.12))
fig.tight_layout(); fig.savefig(OUT / "figs" / "scaling.pdf"); plt.close(fig)

# ================================================================== figure: kernel concentration (28 px, Phase 1 check)
kc = json.load(open(RES / "kernel_concentration.json"))
fig, ax = plt.subplots(figsize=(3.5, 2.0))
for (kind, sc_), (col, mk, ls) in zip([("z", "0.1"), ("z", "1.0"), ("zz", "0.1"), ("zz", "1.0")], STY.values()):
    qs = sorted(int(key.split("_")[2]) for key in kc if key.startswith(f"{kind}_{sc_}_"))
    ax.plot(qs, [kc[f"{kind}_{sc_}_{n}"][0] for n in qs], color=col, marker=mk, ls=ls, ms=3.5,
            label=f"{kind.upper()} map, $\\sigma$ = {sc_}")
ax.set_yscale("log"); ax.set_xlabel("qubits"); ax.set_ylabel("mean off-diagonal $k(x,x')$")
ax.legend(fontsize=6.2, loc="lower left"); fig.tight_layout(); fig.savefig(OUT / "figs" / "concentration.pdf"); plt.close(fig)
for kind, sc_ in (("zz", "1.0"), ("zz", "0.1"), ("z", "0.1")):
    facts[f"conc{kind.upper()}{'One' if sc_ == '1.0' else 'Tenth'}Eight"] = kc[f"{kind}_{sc_}_8"][0]
facts["concZZOneSixteen"] = kc["zz_1.0_16"][0]

# ================================================================== numbers.tex
def fmt(v):
    if isinstance(v, (int, np.integer)):
        return f"{v:,}".replace(",", "{,}")
    if v != 0 and abs(v) < 0.01:
        m, e_ = f"{v:.1e}".split("e")
        return f"\\ensuremath{{{m}\\times10^{{{int(e_)}}}}}"
    if abs(v) >= 1000:
        return f"{v:,.0f}".replace(",", "{,}")
    return f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}"
tex = ["% generated by src/analyze_paper.py; do not edit"]
PCT = re.compile(r"(Util|SmallestScale|LargestScale|Edge|CLow|Eff[A-Z]|ExplVar|explVar)")
for kname, v in facts.items():
    assert re.fullmatch(r"[A-Za-z]+", kname), kname
    val = f"{100 * v:.1f}\\%" if PCT.search(kname) else fmt(v)
    tex.append(f"\\newcommand{{\\{kname}}}{{{val}}}")
(OUT / "generated" / "numbers.tex").write_text("\n".join(tex) + "\n")
json.dump({k_: (float(v) if not isinstance(v, (int, np.integer)) else int(v)) for k_, v in facts.items()},
          open(OUT / "generated" / "numbers.json", "w"), indent=1)
print(json.dumps({k_: (round(float(v), 4) if not isinstance(v, (int, np.integer)) else int(v)) for k_, v in facts.items()}, indent=0))
