"""Paired statistics for the quantum-vs-classical comparison (pure functions, unit-tested).

All differences are paired by training sample: the same (finding, positives, seed, features) for both
models, scored on the same test set. Seed-level variation is therefore the unit of replication.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def bootstrap_ci(v: np.ndarray, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean of paired differences."""
    v = np.asarray(v, float)
    boot = np.random.default_rng(seed).choice(v, (n_boot, len(v))).mean(1)
    return float(np.percentile(boot, 100 * alpha / 2)), float(np.percentile(boot, 100 * (1 - alpha / 2)))


def tost_paired(v: np.ndarray, margin: float) -> float:
    """Two one-sided t-tests (Schuirmann 1987) on paired differences v against the equivalence
    interval (-margin, +margin). Returns the TOST p-value: the larger of the two one-sided p-values.
    p < alpha means the mean difference is inside the margin."""
    v = np.asarray(v, float)
    p_lo = st.ttest_1samp(v, -margin, alternative="greater").pvalue
    p_hi = st.ttest_1samp(v, margin, alternative="less").pvalue
    return float(max(p_lo, p_hi))


def wilcoxon_p(v: np.ndarray) -> float:
    v = np.asarray(v, float)
    if np.allclose(v, 0):
        return 1.0
    return float(st.wilcoxon(v).pvalue)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values, family-wise error control."""
    p = np.asarray(p, float); m = len(p)
    order = np.argsort(p); adj = np.empty(m); running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    return adj


def seeds_for_power(sd: float, delta: float, alpha: float = 0.05, power: float = 0.9) -> float:
    """Number of paired seeds for a two-sided test to detect `delta` with the given power (normal approx)."""
    z = st.norm.ppf(1 - alpha / 2) + st.norm.ppf(power)
    return float((z * sd / delta) ** 2)


def utilization(sum_busy: float, wall: float, workers: int) -> float:
    """Fraction of worker time spent computing in a master-worker run."""
    return sum_busy / (wall * workers)


def karp_flatt(speedup: float, p: int) -> float:
    """Experimentally determined serial fraction (Karp & Flatt 1990)."""
    if p == 1:
        return float("nan")
    return (1 / speedup - 1 / p) / (1 - 1 / p)


def weighted_ap(y: np.ndarray, score: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Average precision of one score vector under many bootstrap resamples of the test set at once.

    W holds resample counts, shape (reps, n): row r says how often each test image appears in resample r.
    With all counts 1 this equals sklearn's average_precision_score when the scores have no ties.
    Sorting once and weighting avoids re-sorting 5,000 scores for every resample."""
    o = np.argsort(-np.asarray(score), kind="stable")
    w = np.asarray(W, np.float32)[:, o]
    wy = w * np.asarray(y, np.float32)[o]
    tp, tot = np.cumsum(wy, 1), np.cumsum(w, 1)
    prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
    npos = wy.sum(1)
    return np.divide((wy * prec).sum(1), npos, out=np.zeros_like(npos), where=npos > 0)
