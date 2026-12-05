"""Manifests for labeled chest X-ray datasets, in one common format.

A manifest is a CSV with columns
    path, patient_id, split ("train" | "test" | "valid"), view ("PA" | "AP" | "LAT" | ""), <label columns>
where every label column holds 1 (positive), 0 (negative) or NaN (not mentioned / excluded).
Label columns use the canonical names in CANON, so a model trained on one dataset can be tested on
another.

    python datasets_cxr.py chexpert --root /data/CheXpert-v1.0-small --out manifests/chexpert.csv --uncertain zeros
    python datasets_cxr.py nih      --root /data/nih-cxr14            --out manifests/nih.csv
    python datasets_cxr.py mimic    --root /data/mimic-cxr-jpg/2.1.0  --out manifests/mimic.csv --uncertain zeros

Uncertainty (CheXpert, MIMIC label -1): `zeros` maps to 0 (U-Zeros), `ones` maps to 1 (U-Ones),
`ignore` maps to NaN so those images are dropped for that finding (Irvin et al. 2019).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

# canonical finding name -> column name in each source dataset
CANON = {
    "atelectasis":  {"chexpert": "Atelectasis", "nih": "Atelectasis", "mimic": "Atelectasis"},
    "cardiomegaly": {"chexpert": "Cardiomegaly", "nih": "Cardiomegaly", "mimic": "Cardiomegaly"},
    "consolidation": {"chexpert": "Consolidation", "nih": "Consolidation", "mimic": "Consolidation"},
    "edema":        {"chexpert": "Edema", "nih": "Edema", "mimic": "Edema"},
    "effusion":     {"chexpert": "Pleural Effusion", "nih": "Effusion", "mimic": "Pleural Effusion"},
    "pneumonia":    {"chexpert": "Pneumonia", "nih": "Pneumonia", "mimic": "Pneumonia"},
    "pneumothorax": {"chexpert": "Pneumothorax", "nih": "Pneumothorax", "mimic": "Pneumothorax"},
    "no_finding":   {"chexpert": "No Finding", "nih": "No Finding", "mimic": "No Finding"},
}
FINDINGS = list(CANON)


def _uncertain(v: pd.Series, policy: str) -> pd.Series:
    v = v.astype(float)
    if policy == "zeros":
        v = v.replace(-1.0, 0.0)
    elif policy == "ones":
        v = v.replace(-1.0, 1.0)
    else:
        v = v.replace(-1.0, np.nan)
    return v


def _patient_split(pids: pd.Series, test_frac: float, seed: int) -> pd.Series:
    """Patient-level split: no patient appears in both train and test."""
    u = np.array(sorted(pids.unique()))
    rng = np.random.default_rng(seed)
    test = set(rng.choice(u, int(round(test_frac * len(u))), replace=False))
    return pids.map(lambda p: "test" if p in test else "train")


def chexpert(root: Path, uncertain: str, test_frac: float, seed: int, frontal_only: bool) -> pd.DataFrame:
    """CheXpert v1.0 (full or -small). train.csv rows -> patient-level train/test; valid.csv (radiologist
    labels) kept as split 'valid'. Blank labels in train.csv mean 'not mentioned' -> treated as negative,
    the convention used by the CheXpert authors."""
    frames = []
    for name in ("train", "valid"):
        df = pd.read_csv(root / f"{name}.csv")
        df["patient_id"] = df["Path"].str.extract(r"(patient\d+)")[0]
        # Path starts with "CheXpert-v1.0-small/..." or "CheXpert-v1.0/...": resolve against root's parent
        df["path"] = df["Path"].map(lambda p: str(root.parent / p))
        df["view"] = np.where(df["Frontal/Lateral"] == "Lateral", "LAT", df["AP/PA"].fillna(""))
        out = df[["path", "patient_id", "view"]].copy()
        for k, cols in CANON.items():
            v = df[cols["chexpert"]]
            out[k] = _uncertain(v.fillna(0.0), uncertain) if name == "train" else v.astype(float)
        out["split"] = name
        frames.append(out)
    tr, va = frames
    tr["split"] = _patient_split(tr["patient_id"], test_frac, seed)
    m = pd.concat([tr, va], ignore_index=True)
    return m[m.view != "LAT"] if frontal_only else m


def nih(root: Path, frontal_only: bool = True) -> pd.DataFrame:
    """NIH ChestX-ray14: Data_Entry_2017.csv + official train_val_list.txt / test_list.txt (patient-level)."""
    df = pd.read_csv(root / "Data_Entry_2017.csv")
    if (root / "test_list.txt").exists():               # official patient-level split
        test = set(Path(root / "test_list.txt").read_text().split())
    else:                                               # fallback: our own patient-level split (20% of patients)
        sp = _patient_split(df["Patient ID"].astype(str), 0.2, 0)
        test = set(df["Image Index"][sp == "test"])
    img_dirs = {p.name: p.parent for p in root.glob("images*/**/*.png")} if not (root / "images").is_dir() else None
    def where(f):
        return str((img_dirs[f] if img_dirs else root / "images") / f)
    out = pd.DataFrame({"path": df["Image Index"].map(where), "patient_id": df["Patient ID"].astype(str),
                        "view": df["View Position"], "split": df["Image Index"].map(lambda f: "test" if f in test else "train")})
    labs = df["Finding Labels"].str.split("|")
    for k, cols in CANON.items():
        out[k] = labs.map(lambda L, c=cols["nih"]: float(c in L))
    return out


def mimic(root: Path, uncertain: str) -> pd.DataFrame:
    """MIMIC-CXR-JPG v2.x: chexpert labels per study, metadata per image, official split per image."""
    lab = pd.read_csv(root / "mimic-cxr-2.0.0-chexpert.csv.gz")
    meta = pd.read_csv(root / "mimic-cxr-2.0.0-metadata.csv.gz")[["dicom_id", "subject_id", "study_id", "ViewPosition"]]
    split = pd.read_csv(root / "mimic-cxr-2.0.0-split.csv.gz")[["dicom_id", "split"]]
    df = meta.merge(split, on="dicom_id").merge(lab, on=["subject_id", "study_id"], how="left")
    sid = df.subject_id.astype(str)
    out = pd.DataFrame({
        "path": [str(root / "files" / f"p{s[:2]}" / f"p{s}" / f"s{st}" / f"{d}.jpg") for s, st, d in zip(sid, df.study_id, df.dicom_id)],
        "patient_id": sid, "view": df.ViewPosition.fillna(""),
        "split": df.split.map({"train": "train", "validate": "train", "test": "test"})})
    for k, cols in CANON.items():
        out[k] = _uncertain(df[cols["mimic"]].fillna(0.0), uncertain)
    return out[out.view.isin(["PA", "AP"])]


def chestmnist(npz: Path) -> pd.DataFrame:
    """The 28x28 pilot data, as a manifest pointing at array rows instead of files."""
    from common import LABELS
    d = np.load(npz, allow_pickle=False)
    rows = []
    for split, key in (("train", "train"), ("train", "val"), ("test", "test")):
        y = d[f"{key}_labels"]
        for i in range(len(y)):
            rows.append([f"{key}:{i}", "", split, "PA"] + [float(y[i, LABELS.index(n)]) if n in LABELS else np.nan for n in FINDINGS])
    return pd.DataFrame(rows, columns=["path", "patient_id", "split", "view"] + FINDINGS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["chexpert", "nih", "mimic", "chestmnist"])
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--uncertain", choices=["zeros", "ones", "ignore"], default="zeros")
    ap.add_argument("--test_frac", type=float, default=0.2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all_views", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    m = {"chexpert": lambda: chexpert(root, a.uncertain, a.test_frac, a.seed, not a.all_views),
         "nih": lambda: nih(root, not a.all_views), "mimic": lambda: mimic(root, a.uncertain),
         "chestmnist": lambda: chestmnist(root)}[a.dataset]()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    m.to_csv(a.out, index=False)
    print(f"{a.dataset}: {len(m):,} images, {m.patient_id.nunique():,} patients")
    print(m.groupby("split")[FINDINGS].agg(lambda v: f"{int(np.nansum(v)):,} / {v.notna().sum():,}").T.to_string())
