"""Summarize the best-shot quantum check: mean AUPRC per model and paired quantum-minus-best-classical."""
import glob, json, sys
import numpy as np, pandas as pd

R = "../results"; rows = []
for run in ("best_pca8", "best_pls8", "best_pls12"):
    for p in glob.glob(f"{R}/{run}/rank_*.jsonl"):
        for l in open(p):
            r = json.loads(l); r["run"] = run; rows.append(r)
df = pd.DataFrame(rows)
if df.empty:
    sys.exit("no results yet")
Q = ["qsvm_z", "pqk_z", "pqk_zz", "vqc_z", "vqc_reup_z"]; CL = ["logreg", "svm_rbf", "mlp"]
tab = df.pivot_table(index=["run", "model"], columns="n_pos", values="auprc", aggfunc="mean").round(3)
print(tab.to_string())
out = []
rng = np.random.default_rng(0)
for run, g in df.groupby("run"):
    piv = g.pivot_table(index=["n_pos", "seed"], columns="model", values="auprc")
    best_cl = piv[[c for c in CL if c in piv]].max(axis=1)            # oracle best classical per sample (favours classical)
    for q in [c for c in Q if c in piv]:
        for n, v in (piv[q] - piv["svm_rbf"]).groupby(level="n_pos"):
            v = v.values; boot = rng.choice(v, (4000, len(v))).mean(1)
            out.append(dict(run=run, quantum=q, vs="svm_rbf", n_pos=n, mean=v.mean(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5)))
        for n, v in (piv[q] - best_cl).groupby(level="n_pos"):
            out.append(dict(run=run, quantum=q, vs="best_classical", n_pos=n, mean=v.values.mean(), lo=np.nan, hi=np.nan))
P = pd.DataFrame(out); P.to_csv(f"{R}/bestshot_paired.csv", index=False)
print("\nquantum minus RBF-SVM (paired, 4 seeds; 95% bootstrap CI)")
print(P[P.vs == "svm_rbf"].pivot_table(index=["run", "quantum"], columns="n_pos", values="mean").round(4).to_string())
print("cells with CI above 0:", int((P[P.vs == "svm_rbf"].lo > 0).sum()), "of", int((P.vs == "svm_rbf").sum()),
      "| below 0:", int((P[P.vs == "svm_rbf"].hi < 0).sum()))
best = df[df.model.isin(Q + CL)].groupby(["run", "n_pos", "model"]).auprc.mean().reset_index()
best["fam"] = np.where(best.model.isin(Q), "quantum", "classical")
B = best.groupby(["run", "n_pos", "fam"]).auprc.max().unstack(); B["q_minus_c"] = B.quantum - B.classical
print("\nbest quantum mean − best classical mean\n", B.round(4).to_string())
json.dump(dict(table=tab.reset_index().to_dict(orient="records")), open(f"{R}/bestshot_summary.json", "w"), default=float)
