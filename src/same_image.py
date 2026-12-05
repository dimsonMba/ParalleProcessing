"""Same-image resolution check: pair each fit at 224 px with the same fit on the same images shrunk to 28 px.

Both sweeps draw identical training samples (they depend only on labels, split and seed) and score the same
5,000 test images, so AUROC and AUPRC can be compared fit by fit. A cell is (finding, positives, qubits, model);
its 20 seeds give paired differences, tested with Wilcoxon and Holm-corrected over all cells.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import stats

KEY = ["task", "model"]
CELL = ["cond", "n_pos", "d", "model"]


def pair(hi: pd.DataFrame, lo: pd.DataFrame) -> pd.DataFrame:
    """One row per fit present in both sweeps, with hi-minus-lo differences."""
    J = hi.merge(lo[KEY + ["auroc", "auprc"]], on=KEY, suffixes=("_hi", "_lo"), validate="one_to_one")
    return J.assign(dAUROC=J.auroc_hi - J.auroc_lo, dAUPRC=J.auprc_hi - J.auprc_lo)


def cells(J: pd.DataFrame, metric: str = "dAUROC", alpha: float = 0.05) -> pd.DataFrame:
    rows = [dict(zip(CELL, k), n=len(g), mean=g[metric].mean(), p=stats.wilcoxon_p(g[metric].values))
            for k, g in J.groupby(CELL)]
    C = pd.DataFrame(rows)
    C["p_holm"] = stats.holm(C.p.values)
    C["sig"] = np.where(C.p_holm < alpha, np.sign(C["mean"]), 0).astype(int)
    return C


def table_lines(J: pd.DataFrame, C: pd.DataFrame, models, findings, names, with_total: bool = True) -> list[str]:
    """Rows: model; columns: mean dAUROC per finding, then Holm-significant cells higher / lower / total."""
    out = []
    for m in models:
        if m not in set(J.model):
            continue
        per = J[J.model == m].groupby("cond").dAUROC.mean()
        g = C[C.model == m]
        out.append(f"{names[m]} & " + " & ".join(f"${per[c]:+.3f}$" for c in findings)
                   + f" & {int((g.sig > 0).sum())} & {int((g.sig < 0).sum())}" + (f" & {len(g)}" if with_total else "") + " \\\\")
    return out
