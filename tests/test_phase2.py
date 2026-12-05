"""Phase 2 designs 1 (regional kernels) and 2 (left-right symmetry), on synthetic data only."""
import json, subprocess, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pytest
import torch

import models
import qkernel
import reduce as red
import zones

SRC = pathlib.Path(__file__).parents[1] / "src"


# ------------------------------------------------------------------------------- zone pooling
def test_zone_slices_7x7():
    sl = zones.zone_slices(7, 7)
    rows = [(r.start, r.stop) for r, _ in sl]; cols = [(c.start, c.stop) for _, c in sl]
    assert rows == [(0, 2), (0, 2), (2, 5), (2, 5), (5, 7), (5, 7)]
    assert cols == [(0, 3), (4, 7)] * 3                     # midline column 3 in neither half
    assert zones.zone_cells(7, 7).tolist() == [6, 6, 9, 9, 6, 6]


def test_zone_pool_picks_the_right_cells():
    fm = np.zeros((2, 3, 7, 7))
    for i, (r, c) in enumerate(zones.zone_slices(7, 7)):
        fm[:, :, r, c] = i + 1                              # each zone filled with its own label
    fm[:, :, :, 3] = 100.0                                  # midline must not leak into any zone
    out = zones.zone_pool(fm)
    assert out.shape == (2, 6, 3)
    assert np.allclose(out[0, :, 0], np.arange(1, 7))
    tout = zones.zone_pool(torch.as_tensor(fm))
    assert tuple(tout.shape) == (2, 6, 3) and np.allclose(tout.numpy(), out)


def test_halves_from_zones_equal_mean_over_half():
    fm = np.random.default_rng(0).normal(size=(4, 5, 7, 7))
    h = zones.halves_from_zones(zones.zone_pool(fm))
    assert h.shape == (4, 2, 5)
    assert np.allclose(h[:, 0], fm[:, :, :, 0:3].mean((-2, -1)))
    assert np.allclose(h[:, 1], fm[:, :, :, 4:7].mean((-2, -1)))


def test_extract_features_writes_zone_file(tmp_path, monkeypatch):
    import extract_features as ef
    W = torch.randn(1024, 1, 1, 1) * 0.01

    def fake_encoder(name, weights, device, zones=False):     # 1024 x 7 x 7 map, like DenseNet at 224 px
        prep = lambda u8: torch.nn.functional.interpolate(u8.float().unsqueeze(1), size=(224, 224))
        def fwd(x):
            f = torch.relu(torch.nn.functional.conv2d(torch.nn.functional.avg_pool2d(x, 32), W))
            p = f.mean((-2, -1))
            return (p, ef.zone_pool(f)) if zones else p
        return prep, fwd
    monkeypatch.setattr(ef, "load_encoder", fake_encoder)
    imgs = np.random.default_rng(0).integers(0, 255, (5, 64, 64), dtype=np.uint8)
    np.save(tmp_path / "imgs.npy", imgs)
    monkeypatch.setattr(sys, "argv", ["x", "--images", str(tmp_path / "imgs.npy"), "--out", str(tmp_path / "f"),
                                      "--batch", "2", "--zones"])
    ef.main()
    F, Fz = np.load(tmp_path / "f" / "features.npy"), np.load(tmp_path / "f" / "features_zones.npy")
    assert F.shape == (5, 1024) and Fz.shape == (5, 6, 1024)
    meta = json.load(open(tmp_path / "f" / "features_zones.json"))
    assert meta["zones"] == zones.ZONE_NAMES and meta["cols"][0] == [0, 3]


# ----------------------------------------------------------------------------------- reduction
def test_zone_pca_fit_on_training_pool_only():
    rng = np.random.default_rng(1)
    Fz = rng.normal(size=(80, 6, 20)); tr = np.r_[np.ones(60, bool), np.zeros(20, bool)]
    Z, ps, _ = red.zone_pca(Fz, tr, 5)
    assert Z.shape == (80, 6, 5)
    assert np.allclose(Z[tr].std(0), 1.0)                   # unit variance on the training pool
    Fz2 = Fz.copy(); Fz2[~tr] *= 50                         # test rows must not move the fit
    Z2, _, _ = red.zone_pca(Fz2, tr, 5)
    assert np.allclose(np.abs(Z[tr]), np.abs(Z2[tr]))
    for j in range(6):                                      # each zone its own PCA = flat PCA of that zone
        assert np.allclose(np.abs(Z[:, j]), np.abs(red.fit_pca(Fz[:, j], tr, 5)[0]))


def test_shared_pca_puts_both_halves_in_one_space():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(50, 1, 12))
    Fh = np.concatenate([base, base], axis=1)               # perfectly symmetric images
    Z, _, _ = red.shared_pca(Fh, np.ones(50, bool), 4)
    assert Z.shape == (50, 2, 4) and np.allclose(Z[:, 0], Z[:, 1])


def test_reduce_cli_modes(tmp_path):
    rng = np.random.default_rng(3)
    np.save(tmp_path / "fz.npy", rng.normal(size=(40, 6, 16))); np.save(tmp_path / "f.npy", rng.normal(size=(40, 16)))
    np.save(tmp_path / "split.npy", np.r_[np.zeros(30, int), np.ones(10, int)])
    for mode, src, shape in (("flat", "f", (40, 8)), ("zones", "fz", (40, 6, 8)), ("halves", "fz", (40, 2, 8))):
        subprocess.run([sys.executable, "reduce.py", "--feats", str(tmp_path / f"{src}.npy"), "--split",
                        str(tmp_path / "split.npy"), "--out", str(tmp_path / f"{mode}.npy"), "--k", "8", "--mode", mode],
                       cwd=SRC, check=True, capture_output=True)
        assert np.load(tmp_path / f"{mode}.npy").shape == shape


# -------------------------------------------------------------------------------------- kernels
def _psd(K):
    return np.allclose(K, K.T, atol=1e-10) and np.linalg.eigvalsh((K + K.T) / 2).min() > -1e-8


def test_zone_kernel_matches_pennylane_circuit_4_qubits():
    X = np.random.default_rng(4).uniform(-1.5, 1.5, (5, 6, 4))
    for kind in ("z", "zz"):
        Ks = qkernel.zone_kernels(X, None, kind)
        assert Ks.shape == (6, 5, 5)
        j = 2                                               # one zone, one overlap circuit per entry
        Kp = np.array([[qkernel.pair_circuit_entry(a, b, kind, 2, "default.qubit") for b in X[:, j]] for a in X[:, j]])
        assert np.abs(Ks[j] - Kp).max() < 1e-10


def test_regional_and_lr_kernels_are_psd():
    rng = np.random.default_rng(5)
    Xz, Xh = rng.normal(size=(20, 6, 4)), rng.normal(size=(20, 2, 4))
    for kind in ("z", "zz"):
        Ks = qkernel.zone_kernels(0.3 * Xz, None, kind)
        for rule in ("sum", "prod"):
            K = qkernel.combine_zone_kernels(Ks, rule)
            assert _psd(K) and np.allclose(np.diag(K), 1)
        assert _psd(qkernel.lr_standard_quantum(0.3 * Xh, None, kind))
    for rule in ("sum", "prod"):
        assert _psd(qkernel.combine_zone_kernels(qkernel.rbf_zone_kernels(Xz, None, 0.2), rule))
    std = lambda p, A, B: qkernel.lr_standard_quantum(p * A, None if B is None else p * B, "zz")
    sym = lambda p, X: qkernel.lr_symmetry_quantum(p * X, "zz")
    assert _psd(models._lr_gram(std, sym)(0.3, Xh, None))


def test_prod_rule_rbf_equals_rbf_on_concatenation():
    X = np.random.default_rng(6).normal(size=(9, 6, 3))
    K = qkernel.combine_zone_kernels(qkernel.rbf_zone_kernels(X, None, 0.1), "prod")
    F = X.reshape(9, -1)
    assert np.allclose(K, np.exp(-0.1 * ((F[:, None] - F[None]) ** 2).sum(-1)))


def test_symmetry_score_matches_pennylane_and_is_one_for_symmetric_image():
    rng = np.random.default_rng(7)
    X = rng.uniform(-1, 1, (4, 2, 4))
    s = qkernel.lr_symmetry_quantum(X, "zz")
    ref = [qkernel.pair_circuit_entry(x[0], x[1], "zz", 2, "default.qubit") for x in X]
    assert np.allclose(s, ref, atol=1e-10)
    Xs = np.repeat(X[:, :1], 2, axis=1)
    assert np.allclose(qkernel.lr_symmetry_quantum(Xs, "zz"), 1.0)


# ------------------------------------------------------------------------------- tuning budgets
@pytest.mark.parametrize("grid", ["v1", "v2"])
def test_controls_have_equal_settings_counts(grid):
    models.set_grid(grid)
    try:
        q = models.n_settings("qsvm_zz")
        for m in ("rqk_z_sum", "rqk_zz_prod", "rrbf_sum", "rrbf_prod", "lrq_z", "lrq_zz", "lrc_rbf", "lrc_cos"):
            assert models.n_settings(m) == q, m
    finally:
        models.set_grid("v2")


def test_run_functions_report_params_and_metrics():
    rng = np.random.default_rng(8)
    n_tr, n_te = 60, 30
    ytr = np.r_[np.ones(15, int), np.zeros(45, int)]; yte = np.r_[np.ones(8, int), np.zeros(22, int)]
    Xz = rng.normal(size=(n_tr + n_te, 6, 4)); Xz[:15, 0, 0] += 2; Xz[n_tr:n_tr + 8, 0, 0] += 2
    Xh = rng.normal(size=(n_tr + n_te, 2, 4)); Xh[:15, 0, :] += 1.5; Xh[n_tr:n_tr + 8, 0, :] += 1.5   # asymmetric positives
    models.set_grid("v2")
    rs = [models.run_regional_qsvm("zz", "sum", Xz[:n_tr], ytr, Xz[n_tr:], yte, 0, 0.1),
          models.run_regional_rbf("prod", Xz[:n_tr], ytr, Xz[n_tr:], yte, 0, 0.1),
          models.run_lr_qsvm("z", Xh[:n_tr], ytr, Xh[n_tr:], yte, 0, 0.1),
          models.run_lr_classical("cos", Xh[:n_tr], ytr, Xh[n_tr:], yte, 0, 0.1)]
    assert [r["model"] for r in rs] == ["rqk_zz_sum", "rrbf_prod", "lrq_z", "lrc_cos"]
    for r in rs:
        assert 0 <= r["auprc"] <= 1 and r["_scores"].shape == (n_te,) and "k_offdiag_std" in r
    assert "sym_auprc_train" in rs[2] and "sym_auprc_train" in rs[3]


def test_concentration_check_synthetic(tmp_path):
    out = subprocess.run([sys.executable, "concentration_check.py", "--synthetic", "--n", "30", "--qubits", "4",
                          "--out", str(tmp_path / "c.json")], cwd=SRC, check=True, capture_output=True, text=True)
    res = json.load(open(tmp_path / "c.json"))["designs"]
    assert {"rqk_z_sum", "rqk_zz_prod", "rrbf_sum", "rrbf_prod", "lrq_z", "lrq_zz", "lrc_rbf"} <= set(res)
    assert len(res["rqk_zz_sum"]["4"]) == 6 and "sym_std" in res["lrq_zz"]["4"]["0.1"]
    assert "rqk_zz_sum" in out.stdout


# ---------------------------------------------------------------------------------- tiny sweep
def test_tiny_sweep_with_phase2_models(tmp_path):
    rng = np.random.default_rng(0)
    n_tr, n_te = 300, 120
    y = np.zeros((n_tr + n_te, 14)); j = 2                  # effusion column
    y[rng.choice(n_tr, 60, replace=False), j] = 1; y[n_tr + rng.choice(n_te, 20, replace=False), j] = 1
    Z = rng.normal(size=(n_tr + n_te, 64)); Z[:, 0] += 1.5 * y[:, j]
    Zz = rng.normal(size=(n_tr + n_te, 6, 8)); Zz[:, 4, 0] += 1.5 * y[:, j]
    Zh = rng.normal(size=(n_tr + n_te, 2, 8)); Zh[:, 0, 0] += 1.5 * y[:, j]
    np.save(tmp_path / "labels.npy", y); np.save(tmp_path / "split.npy", np.r_[np.zeros(n_tr, int), np.ones(n_te, int)])
    np.save(tmp_path / "z.npy", Z); np.save(tmp_path / "zz.npy", Zz); np.save(tmp_path / "zh.npy", Zh)
    json.dump({"natural_prev": {"effusion": 0.12}}, open(tmp_path / "pool_info.json", "w"))
    ms = ["qsvm_zz", "rqk_zz_sum", "rqk_z_prod", "rrbf_sum", "lrq_zz", "lrc_rbf", "lrc_cos"]
    cmd = [sys.executable, "sweep.py", "--data", str(tmp_path), "--z", str(tmp_path / "z.npy"),
           "--zones", str(tmp_path / "zz.npy"), "--halves", str(tmp_path / "zh.npy"), "--out", str(tmp_path / "out"),
           "--conditions", "effusion", "--seeds", "1", "--n_pos", "25", "--n_neg", "60", "--qubits", "4",
           "--array-index", "0", "--models", *ms]
    subprocess.run(cmd, cwd=SRC, check=True, capture_output=True, text=True)
    recs = [json.loads(l) for l in open(tmp_path / "out" / "rank_0000.jsonl")]
    assert [r["model"] for r in recs] == ms
    assert all(r["grid"] == "v2" for r in recs)
    assert {r["reduce"] for r in recs if r["model"].startswith(("rqk", "rrbf"))} == {"zone_pca"}
    sc = np.load(tmp_path / "out" / "scores" / "effusion_25_0_4.npz")
    assert sc["rqk_zz_sum"].shape == (120,) and sc["lrc_cos"].shape == (120,)
    tasks = json.loads(subprocess.run(cmd[:-len(ms) - 3] + ["--list-tasks", "--models", *ms], cwd=SRC, check=True,
                                      capture_output=True, text=True).stdout)
    assert tasks[0]["cost"] > 0
