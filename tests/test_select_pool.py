import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np, pandas as pd
from select_pool import select_pool, STUDY


def _manifest(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    pid = rng.integers(0, 1500, n)
    m = pd.DataFrame({"path": [f"img{i}.png" for i in range(n)], "patient_id": pid.astype(str),
                      "split": np.where(pid < 1200, "train", "test"), "view": "PA"})
    for f, p in zip(STUDY, (0.05, 0.12, 0.02, 0.10)):
        m[f] = (rng.random(n) < p).astype(float)
    return m


def test_pool_rules():
    m = _manifest()
    pool, info = select_pool(m, n_train=2000, n_test=500, min_pos=150)
    tr = pool[pool.split == "train"]
    assert all(tr[f].sum() >= min(150, m[(m.split == "train")][f].sum()) for f in STUDY)
    assert (pool.split == "test").sum() == 500
    assert info["patients_overlap"] == 0
    # deployment prevalence comes from the whole training split, not the enriched pool
    assert abs(info["natural_prev"]["edema"] - m[m.split == "train"].edema.mean()) < 1e-12
    assert tr.edema.mean() > info["natural_prev"]["edema"]


def test_deterministic():
    m = _manifest()
    a, _ = select_pool(m, 2000, 500, 150, seed=3); b, _ = select_pool(m, 2000, 500, 150, seed=3)
    assert a.path.tolist() == b.path.tolist()
