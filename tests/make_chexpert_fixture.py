"""Build a SYNTHETIC CheXpert-format folder (CSV layout + JPEG files) from ChestMNIST images, to test
the CheXpert manifest and the parallel preprocessing without the real dataset. Not research data.
    python make_chexpert_fixture.py --npz chestmnist.npz --out /tmp/fixture --n 3000"""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np, pandas as pd
from PIL import Image
from common import LABELS
ap = argparse.ArgumentParser(); ap.add_argument("--npz", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=3000)
a = ap.parse_args()
d = dict(np.load(a.npz, allow_pickle=False)); rng = np.random.default_rng(0)
root = pathlib.Path(a.out) / "CheXpert-v1.0-small"
cols = {"No Finding": None, "Enlarged Cardiomediastinum": None, "Cardiomegaly": "cardiomegaly", "Lung Opacity": None, "Lung Lesion": "nodule",
        "Edema": "edema", "Consolidation": "consolidation", "Pneumonia": "pneumonia", "Atelectasis": "atelectasis", "Pneumothorax": "pneumothorax",
        "Pleural Effusion": "effusion", "Pleural Other": None, "Fracture": None, "Support Devices": None}
for split, n in (("train", a.n), ("valid", 200)):
    src = "train" if split == "train" else "test"
    idx = rng.choice(len(d[f"{src}_labels"]), n, replace=False); rows = []
    for k, i in enumerate(idx):
        pid = f"patient{(k // 3) + (0 if split == 'train' else 90000):05d}"; study = k % 3 + 1
        p = root / split / pid / f"study{study}" / "view1_frontal.jpg"; p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(d[f"{src}_images"][i]).resize((320, 390), Image.BICUBIC).save(p, quality=90)
        y = d[f"{src}_labels"][i]
        r = {"Path": str(p.relative_to(root.parent)), "Sex": "Female", "Age": 60, "Frontal/Lateral": "Frontal", "AP/PA": "PA"}
        for c, src_name in cols.items():
            v = float(y[LABELS.index(src_name)]) if src_name else (float(y.sum() == 0) if c == "No Finding" else np.nan)
            if split == "train" and v == 1.0 and rng.random() < 0.1:
                v = -1.0                                   # some uncertain labels, as in CheXpert
            if split == "train" and v == 0.0 and rng.random() < 0.5:
                v = np.nan                                 # blanks = not mentioned
            r[c] = v
        rows.append(r)
    pd.DataFrame(rows).to_csv(root / f"{split}.csv", index=False)
print("fixture at", root)
