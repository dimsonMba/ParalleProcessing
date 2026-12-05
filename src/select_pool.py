"""Phase 2, Step 1: pick the study pool from a full-resolution manifest with Phase 1's rules.

Phase 1 (make_pool.py, ChestMNIST) used a random draw of 14,000 images from the official training patients,
topped up so every study finding has at least 1,200 positives (needed to resample 500 positives over 20
seeds), and 5,000 random images from the official test patients at natural prevalence. This script applies
the same rules to any manifest from datasets_cxr.py, so the 224 px rerun differs from Phase 1 only in
resolution, not in pool design.

    python select_pool.py --manifest manifests/nih.csv --out manifests/nih_pool.csv
    mpiexec -n 32 python preprocess_parallel.py --manifest manifests/nih_pool.csv --out $QCXR_DATA/nih224 \
        --size 224 --natural_prev manifests/nih_pool.prev.json

The pool is enriched with positives, so the deployment prevalence used for calibration must come from the
whole training split, not from the pool. It is written next to the pool as <out>.prev.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STUDY = ["pneumothorax", "effusion", "edema", "atelectasis"]


def select_pool(m: pd.DataFrame, n_train: int = 14000, n_test: int = 5000, min_pos: int = 1200,
                findings=STUDY, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    tr, te = m.index[m.split == "train"], m.index[m.split == "test"]
    sel = set(rng.choice(tr, min(n_train, len(tr)), replace=False).tolist())
    topped = {}
    for f in findings:                                  # same order and rule as make_pool.py
        pos = m.index[(m.split == "train") & (m[f] == 1)]
        have = [i for i in pos if i in sel]
        need = min_pos - len(have)
        if need > 0:
            extra = [i for i in pos if i not in sel]
            take = rng.choice(extra, min(need, len(extra)), replace=False).tolist()
            sel.update(take); topped[f] = len(take)
    test = rng.choice(te, min(n_test, len(te)), replace=False)
    pool = pd.concat([m.loc[sorted(sel)], m.loc[np.sort(test)]])
    trm = m[m.split == "train"]
    info = dict(natural_prev={f: float(np.nanmean(trm[f])) for f in findings},
                n_train=int(len(sel)), n_test=int(len(test)), topped_up=topped,
                train_pos={f: int(np.nansum(pool[pool.split == "train"][f])) for f in findings},
                test_pos={f: int(np.nansum(pool[pool.split == "test"][f])) for f in findings},
                patients_overlap=int(len(set(pool[pool.split == "train"].patient_id) & set(pool[pool.split == "test"].patient_id))))
    return pool, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_train", type=int, default=14000); ap.add_argument("--n_test", type=int, default=5000)
    ap.add_argument("--min_pos", type=int, default=1200); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pool, info = select_pool(pd.read_csv(a.manifest), a.n_train, a.n_test, a.min_pos, seed=a.seed)
    if info["patients_overlap"]:
        raise SystemExit(f"{info['patients_overlap']} patients are in both train and test: the manifest split is not patient-level")
    pool.to_csv(a.out, index=False)
    json.dump(info, open(Path(a.out).with_suffix(".prev.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))
