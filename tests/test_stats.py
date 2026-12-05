import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import stats


def test_holm_matches_hand_computation():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    # sorted 0.01,0.03,0.04,0.20 -> 0.04, 0.09, 0.09 (monotone), 0.20
    assert np.allclose(stats.holm(p), [0.04, 0.09, 0.09, 0.20])


def test_tost_equivalent_and_not():
    rng = np.random.default_rng(0)
    near_zero = rng.normal(0.0, 0.005, 20)
    far = rng.normal(0.05, 0.005, 20)
    assert stats.tost_paired(near_zero, 0.02) < 0.05
    assert stats.tost_paired(far, 0.02) > 0.5


def test_bootstrap_ci_contains_mean():
    v = np.random.default_rng(1).normal(0.01, 0.01, 30)
    lo, hi = stats.bootstrap_ci(v)
    assert lo < v.mean() < hi


def test_power_formula():
    # sd = delta -> (1.96 + 1.2816)^2 = 10.5
    assert abs(stats.seeds_for_power(0.02, 0.02) - 10.51) < 0.05


def test_utilization_and_karp_flatt():
    assert stats.utilization(90.0, 10.0, 10) == 0.9
    assert abs(stats.karp_flatt(2.0, 2)) < 1e-12          # perfect speedup -> serial fraction 0
    assert abs(stats.karp_flatt(1.0, 4) - 1.0) < 1e-12    # no speedup -> serial fraction 1


def test_weighted_ap_matches_sklearn_and_resamples():
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(2)
    y = (rng.random(400) < 0.1).astype(int); s = rng.normal(size=400) + y
    assert np.isclose(stats.weighted_ap(y, s, np.ones((1, 400)))[0], average_precision_score(y, s))
    idx = rng.integers(0, 400, 400)                                  # one explicit resample
    W = np.bincount(idx, minlength=400)[None, :]
    assert np.isclose(stats.weighted_ap(y, s, W)[0], average_precision_score(y[idx], s[idx]), atol=1e-6)
