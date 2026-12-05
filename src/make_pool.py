"""Build the labelled pool from ChestMNIST (NIH ChestX-ray14, official patient-level splits).

train pool: random draw from the official train split, topped up so every pilot condition has
            >= `min_pos` positives (needed to resample 500 positives across seeds).
test set  : random draw from the official test split at its natural prevalence (never resampled).
"""
import argparse, json
import numpy as np
from common import LABELS, CONDITIONS

ap = argparse.ArgumentParser()
ap.add_argument("--npz", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n_train", type=int, default=14000); ap.add_argument("--n_test", type=int, default=5000)
ap.add_argument("--min_pos", type=int, default=1200); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
d = np.load(a.npz, allow_pickle=False); rng = np.random.default_rng(a.seed)
ytr = d["train_labels"]; sel = set(rng.choice(len(ytr), a.n_train, replace=False).tolist())
for c in CONDITIONS:
    j = LABELS.index(c); pos = np.flatnonzero(ytr[:, j]); have = [i for i in pos if i in sel]
    need = a.min_pos - len(have)
    if need > 0:
        sel.update(rng.choice([i for i in pos if i not in sel], need, replace=False).tolist())
tr = np.array(sorted(sel)); te = np.sort(rng.choice(len(d["test_labels"]), a.n_test, replace=False))
imgs = np.concatenate([d["train_images"][tr], d["test_images"][te]])
labels = np.concatenate([ytr[tr], d["test_labels"][te]]); split = np.r_[np.zeros(len(tr), int), np.ones(len(te), int)]
np.save(f"{a.out}/images.npy", imgs); np.save(f"{a.out}/labels.npy", labels); np.save(f"{a.out}/split.npy", split)
info = dict(natural_prev={c: float(ytr[:, LABELS.index(c)].mean()) for c in CONDITIONS}, n_train=len(tr), n_test=len(te),
            train_pos={c: int(labels[split == 0, LABELS.index(c)].sum()) for c in CONDITIONS},
            test_pos={c: int(labels[split == 1, LABELS.index(c)].sum()) for c in CONDITIONS})
json.dump(info, open(f"{a.out}/pool_info.json", "w"), indent=1); print(info)
