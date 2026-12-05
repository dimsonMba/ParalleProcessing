"""Explainability for the supervised system: where does each model look, and what drives its decision?

1. Grad-CAM heatmaps (Selvaraju et al. 2017)
   - pretrained DenseNet-121, for its own output of the finding (e.g. "Effusion")
   - the end-to-end CNN, trained here on one rare-data sample
2. Input-component importance: AUPRC lost on the test set when one PCA component is shuffled
   (permutation importance), for classical and quantum models trained on the same sample.
3. Image-space attribution for ANY model, including quantum ones: each PCA component is a function of
   the image through the DenseNet, so its gradient is a saliency map; weighting those maps by a model's
   component importance shows where that model's evidence lies on the X-ray.
4. Agreement with radiologist masks (when --masks is given, e.g. SIIM-ACR pneumothorax):
   pointing game (does the heatmap peak fall inside the mask?) and fraction of heat inside the mask.

    python explain.py --cond effusion --n_pos 500 --qubits 8 --data ../data --weights <densenet .pt> [--masks masks.npy]
"""
from __future__ import annotations

import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.svm import SVC

import models, qkernel
from common import LABELS

XRV_NAME = {"effusion": "Effusion", "pneumothorax": "Pneumothorax", "edema": "Edema", "atelectasis": "Atelectasis"}


# --------------------------------------------------------------------------- Grad-CAM
def gradcam(forward_feats, head, x):
    """forward_feats: x -> conv feature map A (B,C,h,w); head: A -> score (B,). Returns (B,H,W) in [0,1]."""
    A = forward_feats(x); A.retain_grad()
    head(A).sum().backward()
    w = A.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    return (cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-9)).detach().numpy()


def densenet_parts(weights):
    model = torch.load(weights, map_location="cpu", weights_only=False).eval()
    def prep(u8):
        x = torch.as_tensor(np.asarray(u8), dtype=torch.float32).unsqueeze(1) / 255.0
        return (2 * F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False) - 1) * 1024.0
    feats = lambda x: model.features(x)
    def pooled(A):
        return F.adaptive_avg_pool2d(F.relu(A), 1).flatten(1)
    return model, prep, feats, pooled


# --------------------------------------------------------------------------- mask agreement
def mask_agreement(cams, masks):
    """Pointing game hit rate and mean fraction of heat inside the mask."""
    hits, frac = [], []
    for c, m in zip(cams, masks):
        m = np.asarray(m) > 0
        if m.shape != c.shape:
            m = np.asarray(torch.nn.functional.interpolate(torch.as_tensor(m[None, None], dtype=torch.float32), size=c.shape)[0, 0]) > 0.5
        i = np.unravel_index(np.argmax(c), c.shape)
        hits.append(bool(m[i])); frac.append(float(c[m].sum() / (c.sum() + 1e-9)))
    return dict(pointing_game=float(np.mean(hits)), heat_in_mask=float(np.mean(frac)), n=len(hits))


# --------------------------------------------------------------------------- component importance
def permutation_importance(score_fn, X, y, reps=5, seed=0):
    rng = np.random.default_rng(seed); base = average_precision_score(y, score_fn(X)); out = []
    for k in range(X.shape[1]):
        drops = []
        for _ in range(reps):
            Xp = X.copy(); Xp[:, k] = rng.permutation(Xp[:, k]); drops.append(base - average_precision_score(y, score_fn(Xp)))
        out.append(float(np.mean(drops)))
    return np.array(out), float(base)


def fit_models(Xtr, ytr, seed):
    """Fit one representative per family with light CV tuning (training data only); return score functions."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    cv = StratifiedKFold(3, shuffle=True, random_state=seed); d = Xtr.shape[1]; out = {}
    lr = GridSearchCV(LogisticRegression(class_weight="balanced", max_iter=2000), {"C": [0.01, 0.1, 1, 10]}, scoring="average_precision", cv=cv).fit(Xtr, ytr)
    out["Logistic regression"] = lr.decision_function
    sv = GridSearchCV(SVC(class_weight="balanced"), {"C": [0.1, 1, 10], "gamma": [0.3 / d, 1 / d, 3 / d]}, scoring="average_precision", cv=cv).fit(Xtr, ytr)
    out["RBF-SVM"] = sv.decision_function
    best = None
    for sc in models.qsvm_scales():
        K = qkernel.quantum_kernel(sc * Xtr, None, "z")
        g = GridSearchCV(SVC(kernel="precomputed", class_weight="balanced"), {"C": models.QSVM_C}, scoring="average_precision", cv=cv).fit(K, ytr)
        if best is None or g.best_score_ > best[0]:
            best = (g.best_score_, sc, g.best_estimator_)
    _, sc, est = best
    out["Quantum kernel SVM (Z)"] = lambda X, sc=sc, est=est: est.decision_function(qkernel.quantum_kernel(sc * X, sc * Xtr, "z"))
    vq = models.VQC(d, steps=80, seed=seed, kind="z", scale=models.VQC_SCALE["z"], single=True).fit(Xtr, ytr)
    out["Variational quantum (Z)"] = vq.decision_function
    return out


# --------------------------------------------------------------------------- component saliency
def component_saliency(model, prep, feats, pooled, P, imgs, d):
    """|d PC_k / d pixel| for k < d, through the frozen DenseNet. Returns (n_img, d, 224, 224)."""
    mu, sd, V, zsd = (torch.as_tensor(P[k], dtype=torch.float32) for k in ("mu", "sd", "V", "zsd"))
    maps = []
    for u8 in imgs:
        x = prep(u8[None]).requires_grad_(True)
        pcs = ((pooled(feats(x)) - mu) / sd) @ V[:, :d] / zsd[:d]
        per = []
        for k in range(d):
            g, = torch.autograd.grad(pcs[0, k], x, retain_graph=True)
            m = F.avg_pool2d(g.abs(), 9, stride=1, padding=4)[0, 0]          # smooth pixel noise
            per.append((m / (m.max() + 1e-12)).numpy())
        maps.append(np.stack(per))
    return np.stack(maps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="effusion"); ap.add_argument("--n_pos", type=int, default=500); ap.add_argument("--n_neg", type=int, default=1000)
    ap.add_argument("--qubits", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="../data"); ap.add_argument("--z", default="../data/pca64.npy")
    ap.add_argument("--weights", required=True); ap.add_argument("--masks", default=None, help="npy (N,H,W) aligned with images.npy")
    ap.add_argument("--n_show", type=int, default=4); ap.add_argument("--out", default="../figs"); ap.add_argument("--res", default="../results")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    info = json.load(open(f"{a.data}/pool_info.json")); names = info.get("label_names", LABELS)
    I = np.load(f"{a.data}/images.npy", mmap_mode="r"); Y = np.load(f"{a.data}/labels.npy"); sp = np.load(f"{a.data}/split.npy")
    Z = np.load(a.z); P = np.load(a.z.replace(".npy", "_params.npz"))
    y = np.nan_to_num(Y[:, names.index(a.cond)]).astype(int)
    rng = np.random.default_rng(a.seed); tr, te = np.flatnonzero(sp == 0), np.flatnonzero(sp == 1)
    idx = np.r_[rng.choice(tr[y[tr] == 1], a.n_pos, replace=False), rng.choice(tr[y[tr] == 0], a.n_neg, replace=False)]
    d = a.qubits; Xtr, ytr, Xte, yte = Z[idx, :d], y[idx], Z[te, :d], y[te]
    show = rng.choice(te[y[te] == 1], a.n_show, replace=False)
    report = dict(cond=a.cond, n_pos=a.n_pos, qubits=d, seed=a.seed)

    # 1. Grad-CAM: pretrained DenseNet output for this finding, and an end-to-end CNN trained on the sample
    model, prep, feats, pooled = densenet_parts(a.weights)
    import torchxrayvision as xrv                       # old checkpoints carry no label list: outputs follow xrv's default order
    j = list(getattr(model, "pathologies", xrv.datasets.default_pathologies)).index(XRV_NAME[a.cond])
    cam_dn = gradcam(feats, lambda A: model.classifier(pooled(A))[:, j], prep(np.asarray(I[show])))
    net = models._small_cnn(torch)
    Xc = torch.as_tensor(np.asarray(I[idx]), dtype=torch.float32).unsqueeze(1) / 255.0
    yc = torch.as_tensor(ytr, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(ytr) - ytr.sum()) / ytr.sum()))
    for ep in range(15):
        net.train(); perm = torch.randperm(len(Xc))
        for b in range(0, len(Xc), 64):
            k = perm[b:b + 64]; opt.zero_grad(); lossf(net(Xc[k]).squeeze(1), yc[k]).backward(); opt.step()
    net.eval()
    body, head = net[:-4], net[-4:]                    # conv trunk | pool-flatten-dropout-linear
    cam_cnn = gradcam(lambda x: body(x), lambda A: head(A).squeeze(1), torch.as_tensor(np.asarray(I[show]), dtype=torch.float32).unsqueeze(1) / 255.0)
    if a.masks:
        Mk = np.load(a.masks, mmap_mode="r")[show]
        report["mask_agreement"] = {"densenet": mask_agreement(cam_dn, Mk), "cnn": mask_agreement(cam_cnn, Mk)}

    # 2. component importance, classical vs quantum, same sample
    fns = fit_models(Xtr, ytr, a.seed)
    imp = {}
    for name, fn in fns.items():
        v, base = permutation_importance(fn, Xte, yte, reps=3, seed=a.seed)
        imp[name] = dict(importance=v.tolist(), auprc=base)
    report["importance"] = imp

    # 3. image-space attribution through the DenseNet
    sal = component_saliency(model, prep, feats, pooled, P, np.asarray(I[show]), d)
    attr = {}
    for name in fns:
        w = np.clip(np.array(imp[name]["importance"]), 0, None); w = w / (w.sum() + 1e-12)
        A_ = np.tensordot(sal, w, axes=([1], [0]))
        attr[name] = A_ / (A_.reshape(len(A_), -1).max(1)[:, None, None] + 1e-12)
    cos = lambda p, q: float((p * q).sum() / (np.linalg.norm(p) * np.linalg.norm(q) + 1e-12))
    report["attribution_similarity_quantum_vs_svm"] = float(np.mean([cos(attr["Quantum kernel SVM (Z)"][i], attr["RBF-SVM"][i]) for i in range(len(show))]))
    report["attribution_similarity_quantum_vs_logreg"] = float(np.mean([cos(attr["Quantum kernel SVM (Z)"][i], attr["Logistic regression"][i]) for i in range(len(show))]))

    # ---------------- figures
    os.makedirs(a.out, exist_ok=True)
    big = lambda u8: np.asarray(torch.nn.functional.interpolate(torch.as_tensor(np.asarray(u8), dtype=torch.float32)[None, None], size=(224, 224), mode="bilinear")[0, 0])
    cols = [("X-ray (test, positive)", None), ("Grad-CAM: pretrained DenseNet", cam_dn), ("Grad-CAM: CNN trained here", cam_cnn),
            ("Attribution: RBF-SVM", attr["RBF-SVM"]), ("Attribution: quantum kernel SVM", attr["Quantum kernel SVM (Z)"]),
            ("Attribution: variational quantum", attr["Variational quantum (Z)"])]
    fig, axs = plt.subplots(len(show), len(cols), figsize=(2.3 * len(cols), 2.35 * len(show)))
    for r, i in enumerate(show):
        base_img = big(I[i])
        for c, (t, H) in enumerate(cols):
            ax = axs[r, c]; ax.imshow(base_img, cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
            if H is not None:
                h = H[r] if H.shape[-1] == 224 else big(H[r] * 255) / 255
                ax.imshow(h, cmap="inferno", alpha=0.5, vmin=0, vmax=1)
            if r == 0:
                ax.set_title(t, fontsize=8.5)
    fig.suptitle(f"Where the models look — {a.cond}, {a.n_pos} positives, {d} qubits (heat = evidence for the finding)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{a.out}/explain_maps_{a.cond}.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 3.8)); k = np.arange(d); wbar = 0.2
    colors = {"Logistic regression": "#2a78d6", "RBF-SVM": "#7ca3f2", "Quantum kernel SVM (Z)": "#d97706", "Variational quantum (Z)": "#f2b544"}
    for n_, (name, v) in enumerate(imp.items()):
        ax.bar(k + (n_ - 1.5) * wbar, v["importance"], wbar, color=colors[name], label=f"{name} (AUPRC {v['auprc']:.3f})")
    ax.axhline(0, color="#52514e", lw=0.8); ax.set_xticks(k); ax.set_xticklabels([f"PC{i + 1}" for i in k])
    ax.set_ylabel("AUPRC lost when shuffled"); ax.set_xlabel("input component (qubit)"); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"What drives each decision — {a.cond}, {a.n_pos} positives", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{a.out}/explain_importance_{a.cond}.png", dpi=170); plt.close(fig)
    np.savez_compressed(f"{a.res}/explain_maps_{a.cond}.npz", imgs=np.asarray(I[show]), cam_densenet=cam_dn, cam_cnn=cam_cnn,
                        **{"attr_" + k.split(" (")[0].replace(" ", "_").replace("-", "").lower(): v for k, v in attr.items()})
    json.dump(report, open(f"{a.res}/explain_{a.cond}.json", "w"), indent=1)
    print(json.dumps({k_: v_ for k_, v_ in report.items() if k_ != "importance"}, indent=1))
    print({n: round(v["auprc"], 3) for n, v in imp.items()})


if __name__ == "__main__":
    main()
