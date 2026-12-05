"""Collect every number the deck shows into deck/data.json (so each figure on a slide traces to a file)."""
import glob, json
import numpy as np, pandas as pd

R = "/home/claude/qcxr/results"
info = json.load(open("/home/claude/qcxr/data/pool_info.json"))
out = dict(pool=info, cond={})
FAM = {"logreg": "classical", "svm_rbf": "classical", "mlp": "classical",
       "qsvm_z": "quantum", "qsvm_zz": "quantum", "vqc_z": "quantum", "vqc_zz": "quantum"}
n_fits = 0
for cond in ("effusion", "pneumothorax"):
    df = pd.DataFrame([json.loads(l) for p in glob.glob(f"{R}/sweep_{cond}/rank_*.jsonl") for l in open(p)]).drop_duplicates(["task", "model"])
    n_fits += len(df)
    n_pos = sorted(df.n_pos.unique().tolist())
    def mean_by(m, d=None, metric="auprc"):
        s = df[(df.model == m) & ((df.d == d) if d else True)].groupby("n_pos")[metric]
        return [round(float(v), 4) for v in s.mean().reindex(n_pos)], [round(float(v), 4) for v in (s.std() / np.sqrt(s.count())).reindex(n_pos)]
    lines = {}
    for m, d in [("logreg", 8), ("svm_rbf", 8), ("mlp", 8), ("qsvm_z", 8), ("qsvm_zz", 8), ("vqc_z", 8), ("vqc_zz", 8),
                 ("dl_transfer", None), ("dl_cnn", None), ("logreg_pca64", None)]:
        mu, se = mean_by(m, d); mu_r, _ = mean_by(m, d, "auroc")
        lines[m] = dict(auprc=mu, se=se, auroc=mu_r)
    # best quantum vs best classical by cell mean (all d)
    S = df[df.model.isin(FAM)].groupby(["d", "n_pos", "model"]).auprc.mean().reset_index()
    S["fam"] = S.model.map(FAM)
    B = S.groupby(["d", "n_pos", "fam"]).auprc.max().unstack()
    diff = (B.quantum - B.classical)
    P = pd.read_csv(f"{R}/paired_auprc_{cond}.csv")
    def cnt(base, d=None):
        g = P[(P.baseline == base) & ((P.d == d) if d else True)]
        return dict(cells=int(len(g)), better=int((g.ci_lo > 0).sum()), worse=int((g.ci_hi < 0).sum()),
                    lo=round(float(g.mean_diff.min()), 4), hi=round(float(g.mean_diff.max()), 4))
    rt = df[(df.n_train == df.n_train.max()) & ((df.d == 8) | df.model.isin(["dl_transfer", "dl_cnn", "logreg_pca64"]))].groupby("model").t_fit.mean()
    best_cl = {f"{d}|{n}": S[(S.d == d) & (S.n_pos == n) & (S.fam == "classical")].sort_values("auprc").model.iloc[-1] for d in (4, 6, 8) for n in n_pos}
    out["cond"][cond] = dict(n_pos=n_pos, seeds=int(df.seed.nunique()), tasks=int(df.task.nunique()), lines=lines,
                             prev=info["test_pos"][cond] / info["n_test"],
                             best_q_minus_best_c=dict(min=round(float(diff.min()), 4), max=round(float(diff.max()), 4),
                                                     cells=int(diff.size), cells_q_ahead=int((diff > 0).sum())),
                             paired={b: cnt(b) for b in ["logreg", "svm_rbf", "mlp", "dl_transfer", "dl_cnn"]},
                             dl_better_by_npos={int(n): int(g.ci_lo.gt(0).sum()) for n, g in P[P.baseline.isin(["dl_transfer", "dl_cnn"])].groupby("n_pos")},
                             dl_worse_by_npos={int(n): int(g.ci_hi.lt(0).sum()) for n, g in P[P.baseline.isin(["dl_transfer", "dl_cnn"])].groupby("n_pos")},
                             runtime_n1500={k: round(float(v), 3) for k, v in rt.items()},
                             best_classical_by_cell=best_cl,
                             qsvm_scale_counts=df[df.model.str.startswith("qsvm")].params.str.extract(r"scale=([\d.]+)")[0].value_counts().to_dict())
out["n_fits"] = int(n_fits)
# scaling
sc = pd.read_csv(f"{R}/scaling_summary.csv")
out["scaling"] = sc.round(4).replace([np.inf, -np.inf], np.nan).astype(object).where(sc.notna() & ~sc.isin([np.inf]), None).to_dict(orient="records")
out["scaling_extra"] = json.load(open(f"{R}/scaling_extra.json"))
util = {}
for cond in ("effusion", "pneumothorax"):
    m = [json.loads(l) for l in open(f"{R}/sweep_{cond}/run_meta.jsonl")][-1]
    util[cond] = dict(wall=round(m["wall"], 1), sum_busy=round(m["sum_busy"], 1), util=round(m["sum_busy"] / (m["wall"] * m["ranks"]), 4))
out["sweep_util"] = util
ex = [json.loads(l) for l in open(f"{R}/bench_extract.jsonl")]
out["extract"] = ex
# best-shot quantum check + explainability
bs = pd.DataFrame([dict(json.loads(l), run=run) for run in ("best_pca8", "best_pls8", "best_pls12") for p in glob.glob(f"{R}/{run}/rank_*.jsonl") for l in open(p)])
QM = ["qsvm_z", "pqk_z", "pqk_zz", "vqc_z", "vqc_reup_z"]; CLM = ["logreg", "svm_rbf", "mlp"]
m_ = bs.groupby(["run", "n_pos", "model"]).auprc.mean().reset_index()
best_rows = []
for (run, n), g in m_.groupby(["run", "n_pos"]):
    q = g[g.model.isin(QM)].sort_values("auprc").iloc[-1]; c = g[g.model.isin(CLM)].sort_values("auprc").iloc[-1]
    best_rows.append(dict(run=run, n_pos=int(n), best_q=q.model, q=round(float(q.auprc), 4), best_c=c.model, c=round(float(c.auprc), 4)))
bp = pd.read_csv(f"{R}/bestshot_paired.csv"); bp = bp[bp.vs == "svm_rbf"]
out["bestshot"] = dict(rows=best_rows, seeds=int(bs.seed.nunique()), cells=int(len(bp)), better=int((bp.lo > 0).sum()), worse=int((bp.hi < 0).sum()),
                       better_lo=round(float(bp[bp.lo > 0]["mean"].min()), 4), better_hi=round(float(bp[bp.lo > 0]["mean"].max()), 4),
                       pqk_zz_mean=round(float(m_[m_.model == "pqk_zz"].auprc.mean()), 4))
ex = json.load(open(f"{R}/explain_effusion.json"))
out["explain"] = dict(sim_svm=ex["attribution_similarity_quantum_vs_svm"], sim_lr=ex["attribution_similarity_quantum_vs_logreg"],
                      auprc={k: v["auprc"] for k, v in ex["importance"].items()})
json.dump(out, open("/home/claude/qcxr/deck/data.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_fits", "sweep_util")}, indent=1))
for c in out["cond"]:
    o = out["cond"][c]; print(c, o["best_q_minus_best_c"], json.dumps(o["paired"]), o["runtime_n1500"], o["qsvm_scale_counts"])
