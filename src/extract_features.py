"""Distributed data-parallel feature extraction.

Each rank takes a disjoint, strided shard of the image index (the same partition a
torch DistributedSampler produces), runs encoder inference on its own device, and writes a
shard file. Rank 0 merges. Inference needs no gradient sync, so ranks are independent; launch with

    torchrun --nproc_per_node=4 src/extract_features.py ...        # one process per GPU
    srun -N 4 --ntasks-per-node=2 --gpus-per-task=1 python src/extract_features.py ...
    mpiexec -n 2 python src/extract_features.py ...                 # CPU fallback

Encoders: `densenet` = torchxrayvision DenseNet-121 (1024-d pooled features);
          `siglip`  = HF SigLIP vision tower (pooled embedding). SigLIP path is NOT yet run.

`--zones` (DenseNet only) also keeps the final 7x7x1024 feature map and averages it over 6 lung
zones (upper/middle/lower x left/right of the image, see zones.py), writing features_zones.npy
of shape (N, 6, 1024) next to features.npy. The pooled features.npy is unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import host, max_rss_mb, rank_and_world
from zones import ZONE_NAMES, zone_pool, zone_slices


def load_encoder(name: str, weights: str | None, device: torch.device, zones: bool = False):
    """Returns (prep, fwd). fwd(x) gives (B, C) pooled features, or (pooled, (B, 6, C) zone means) if zones."""
    if name == "densenet":
        import torchxrayvision as xrv
        if weights and os.path.exists(weights):
            # official mlmed release checkpoint (full pickled module)
            model = torch.load(weights, map_location="cpu", weights_only=False)
        else:
            model = xrv.models.DenseNet(weights=weights or "densenet121-res224-mimic_ch")
        model = model.to(device).eval()

        def prep(u8: torch.Tensor) -> torch.Tensor:           # (B,H,W) uint8 -> (B,1,224,224) in [-1024,1024]
            x = u8.float().unsqueeze(1) / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            return (2 * x - 1) * 1024.0

        def fwd(x: torch.Tensor) -> torch.Tensor:
            f = F.relu(model.features(x), inplace=False)            # (B, 1024, 7, 7) at 224 px
            pooled = F.adaptive_avg_pool2d(f, 1).flatten(1)
            return (pooled, zone_pool(f)) if zones else pooled
        return prep, fwd
    if name == "siglip":
        if zones:
            raise ValueError("--zones needs a convolutional feature map (densenet)")
        from transformers import AutoModel
        model = AutoModel.from_pretrained(weights or "google/siglip-base-patch16-224").vision_model.to(device).eval()

        def prep(u8):
            x = u8.float().unsqueeze(1).repeat(1, 3, 1, 1) / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            return (x - 0.5) / 0.5

        def fwd(x):
            return model(pixel_values=x).pooler_output
        return prep, fwd
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help=".npy uint8 array (N,H,W)")
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--encoder", default="densenet")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=1, help="intra-op CPU threads per rank")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--zones", action="store_true", help="also write features_zones.npy (N, 6, C) lung-zone means")
    a = ap.parse_args()

    rank, world = rank_and_world()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    if torch.cuda.is_available():
        local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", rank)))
        device = torch.device(f"cuda:{local % torch.cuda.device_count()}")
    else:
        device = torch.device("cpu")

    imgs = np.load(a.images, mmap_mode="r")
    n = a.limit or len(imgs)
    idx = np.arange(rank, n, world)                      # strided shard, like DistributedSampler
    prep, fwd = load_encoder(a.encoder, a.weights, device, zones=a.zones)

    feats, zfeats, t0 = [], [], time.perf_counter()
    with torch.inference_mode():
        for s in range(0, len(idx), a.batch):
            b = torch.from_numpy(np.ascontiguousarray(imgs[idx[s:s + a.batch]])).to(device)
            o = fwd(prep(b))
            if a.zones:
                o, oz = o
                zfeats.append(oz.float().cpu().numpy())
            feats.append(o.float().cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    feats = np.concatenate(feats)
    extra = dict(zfeats=np.concatenate(zfeats)) if a.zones else {}
    np.savez(out / f"shard_{rank:04d}.npz", idx=idx, feats=feats, **extra)
    log = dict(rank=rank, world=world, host=host(), device=str(device), n=int(len(idx)), seconds=dt,
               img_per_s=len(idx) / dt, max_rss_mb=max_rss_mb(), threads=a.threads, encoder=a.encoder)
    (out / f"log_{rank:04d}.json").write_text(json.dumps(log))
    print(json.dumps(log), flush=True)

    if rank == 0:                                        # merge once every shard has landed
        deadline = time.time() + 3600
        while len(list(out.glob("log_*.json"))) < world and time.time() < deadline:
            time.sleep(1)
        full = fz = None
        for r in range(world):
            z = np.load(out / f"shard_{r:04d}.npz")
            if full is None:
                full = np.zeros((n, z["feats"].shape[1]), np.float32)
                if a.zones:
                    fz = np.zeros((n,) + z["zfeats"].shape[1:], np.float32)
            full[z["idx"]] = z["feats"]
            if a.zones:
                fz[z["idx"]] = z["zfeats"]
        np.save(out / "features.npy", full)
        if a.zones:
            np.save(out / "features_zones.npy", fz)
            sl = zone_slices(7, 7)                       # the 224 px DenseNet grid
            (out / "features_zones.json").write_text(json.dumps(dict(
                zones=ZONE_NAMES, grid=[7, 7], rows=[[r.start, r.stop] for r, _ in sl],
                cols=[[c.start, c.stop] for _, c in sl])))


if __name__ == "__main__":
    main()
