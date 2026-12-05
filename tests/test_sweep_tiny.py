"""End-to-end: a tiny sweep in job-array mode (no MPI) on synthetic data."""
import json, subprocess, sys, pathlib
import numpy as np

SRC = pathlib.Path(__file__).parents[1] / "src"


def _data(tmp):
    rng = np.random.default_rng(0)
    n_tr, n_te = 300, 120
    y = np.zeros((n_tr + n_te, 14)); j = 2                    # effusion column
    y[rng.choice(n_tr, 60, replace=False), j] = 1; y[n_tr + rng.choice(n_te, 20, replace=False), j] = 1
    Z = rng.normal(size=(n_tr + n_te, 64)); Z[:, 0] += 1.5 * y[:, j]
    F = rng.normal(size=(n_tr + n_te, 32)); F[:, 0] += y[:, j]
    np.save(tmp / "labels.npy", y); np.save(tmp / "split.npy", np.r_[np.zeros(n_tr, int), np.ones(n_te, int)])
    np.save(tmp / "z.npy", Z); np.save(tmp / "f.npy", F)
    json.dump({"natural_prev": {"effusion": 0.12}, "test_pos": {"effusion": 20}, "n_test": n_te}, open(tmp / "pool_info.json", "w"))


def _run(tmp, *extra):
    cmd = [sys.executable, "sweep.py", "--data", str(tmp), "--z", str(tmp / "z.npy"), "--feats", str(tmp / "f.npy"),
           "--out", str(tmp / "out"), "--conditions", "effusion", "--seeds", "1", "--n_pos", "25", "--n_neg", "60",
           "--qubits", "4", *extra]
    return subprocess.run(cmd, cwd=SRC, capture_output=True, text=True, check=True)


def test_tiny_sweep_writes_metrics_and_scores(tmp_path):
    _data(tmp_path)
    _run(tmp_path, "--array-index", "0", "--models", "logreg", "svm_rbf", "qsvm_z", "vqc_z", "linear_probe", "--vqc-steps", "3")
    recs = [json.loads(l) for l in open(tmp_path / "out" / "rank_0000.jsonl")]
    assert {r["model"] for r in recs} == {"logreg", "svm_rbf", "qsvm_z", "vqc_z", "linear_probe"}
    assert all(r["grid"] == "v2" and "_scores" not in r for r in recs)
    sc = np.load(tmp_path / "out" / "scores" / "effusion_25_0_4.npz")
    assert len(sc["y"]) == 120 and sc["qsvm_z"].shape == (120,)
    # resume: a second run skips the finished task
    _run(tmp_path, "--array-index", "0", "--models", "logreg", "--vqc-steps", "3")
    assert len(open(tmp_path / "out" / "rank_0000.jsonl").readlines()) == len(recs)


def test_cost_order_puts_deep_learning_tasks_first(tmp_path):
    _data(tmp_path)
    out = _run(tmp_path, "--list-tasks", "--qubits", "4", "6", "8", "--n_pos", "500", "--n_neg", "1000")
    order = [t["d"] for t in json.loads(out.stdout)]
    assert order.index(4) < order.index(6)          # 4-qubit tasks carry the DL models (~650 s vs ~140 s)


def test_v3_grid_runs_and_widens_only_svm_C_and_vqc_scale(tmp_path):
    sys.path.insert(0, str(SRC))
    import models
    try:
        models.set_grid("v2")
        v2 = {m: models.n_settings(m) for m in ("qsvm_zz", "svm_rbf", "vqc_zz", "logreg", "mlp")}
        models.set_grid("v3")
        v3 = {m: models.n_settings(m) for m in ("qsvm_zz", "svm_rbf", "vqc_zz", "logreg", "mlp")}
        assert models.svm_C()[0] == 0.01 and models.svm_C()[-1] == 100 and min(models.vqc_scales("zz")) == 0.01
    finally:
        models.set_grid("v2")
    assert v3["qsvm_zz"] == v3["svm_rbf"] == 3 * v2["qsvm_zz"] == 54       # quantum and RBF grids stay equal
    assert v3["vqc_zz"] == 6 and v3["logreg"] == v2["logreg"] and v3["mlp"] == v2["mlp"]
    _data(tmp_path)
    _run(tmp_path, "--array-index", "0", "--grid", "v3", "--models", "svm_rbf", "qsvm_zz", "vqc_zz", "linear_probe", "--vqc-steps", "2")
    recs = [json.loads(l) for l in open(tmp_path / "out" / "rank_0000.jsonl")]
    assert {r["grid"] for r in recs} == {"v3"} and len(recs) == 4
    assert all(np.isfinite(r["auprc"]) for r in recs)
