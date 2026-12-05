import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest
import same_image


def fake(shift, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for c in ("effusion", "edema"):
        for s in range(20):
            for m in ("logreg", "qsvm_z"):
                rows.append(dict(task=f"{c}|100|{s}|8", model=m, cond=c, n_pos=100, d=8, seed=s,
                                 auroc=0.7 + shift * (c == "effusion") + 0.01 * rng.normal(),
                                 auprc=0.2 + 0.01 * rng.normal()))
    return pd.DataFrame(rows)


def test_pair_and_cells_find_a_real_shift_only_where_it_is():
    J = same_image.pair(fake(0.05, 0), fake(0.0, 1))
    assert len(J) == 80 and np.isclose(J[J.cond == "edema"].dAUROC.mean(), 0, atol=0.01)
    C = same_image.cells(J)
    assert len(C) == 4
    assert (C[C.cond == "effusion"].sig == 1).all()
    assert (C[C.cond == "edema"].sig == 0).all()
    lines = same_image.table_lines(J, C, ["logreg", "qsvm_z", "mlp"], ["effusion", "edema"],
                                   {"logreg": "LR", "qsvm_z": "QZ", "mlp": "MLP"})
    assert len(lines) == 2 and lines[0].startswith("LR & $+0.05") and lines[0].endswith("& 1 & 0 & 2 \\\\")


def test_pair_rejects_duplicate_fits():
    lo = fake(0.0, 1)
    with pytest.raises(pd.errors.MergeError):
        same_image.pair(fake(0.0, 0), pd.concat([lo, lo.iloc[:1]]))
