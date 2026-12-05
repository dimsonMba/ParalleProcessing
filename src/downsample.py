"""Same-image resolution check: shrink a prepared image set by an integer factor, keeping its split and labels.

Each output pixel is the mean of an f x f block (area averaging; 224 -> 28 is f = 8), rounded to uint8.
labels.npy, split.npy and the small metadata files are copied unchanged, so sweep.py draws the same training
samples and scores the same test images as on the source set; only the resolution differs.

    python downsample.py --src $SCRATCH/qcxr_data/nih224 --dst $SCRATCH/qcxr_data/nih224_28 --size 28
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import time

import numpy as np


def area_downsample(x: np.ndarray, size: int) -> np.ndarray:
    """(B, H, W) uint8 -> (B, size, size) uint8 by f x f block means; H = W = f * size."""
    b, h, w = x.shape
    f = h // size
    if h != w or f * size != h:
        raise ValueError(f"images are {h}x{w}; need square images whose side is a multiple of {size}")
    m = x.astype(np.float32).reshape(b, size, f, size, f).mean(axis=(2, 4))
    return np.clip(np.rint(m), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--size", type=int, default=28)
    ap.add_argument("--chunk", type=int, default=2048)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.dst, exist_ok=True)
    src = np.load(os.path.join(a.src, "images.npy"), mmap_mode="r")
    out = np.lib.format.open_memmap(os.path.join(a.dst, "images.npy"), mode="w+", dtype=np.uint8,
                                    shape=(src.shape[0], a.size, a.size))
    for s in range(0, src.shape[0], a.chunk):
        out[s:s + a.chunk] = area_downsample(np.asarray(src[s:s + a.chunk]), a.size)
    out.flush()
    keep = ["labels.npy", "split.npy"] + [os.path.basename(p) for e in ("json", "txt", "csv")
                                          for p in glob.glob(os.path.join(a.src, f"*.{e}"))]
    for name in keep:
        shutil.copy2(os.path.join(a.src, name), os.path.join(a.dst, name))
    info = dict(src=a.src, src_shape=list(src.shape), size=a.size, method="area mean of f x f blocks",
                copied=sorted(keep), seconds=time.time() - t0)
    json.dump(info, open(os.path.join(a.dst, "downsample.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
