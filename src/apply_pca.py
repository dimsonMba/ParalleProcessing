"""Project another dataset's features with a PCA fitted elsewhere (for train-on-A, test-on-B).
    python apply_pca.py --feats B/feat/features.npy --params A/pca64_params.npz --out B/pca64_fromA.npy"""
import argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--feats", required=True); ap.add_argument("--params", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
P = np.load(a.params); F = np.load(a.feats).astype(np.float64)
Z = ((F - P["mu"]) / P["sd"]) @ P["V"] / P["zsd"]
np.save(a.out, Z); print(Z.shape)
