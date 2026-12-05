"""Parallel image preprocessing: decode -> grayscale -> resize -> uint8, for every image in a manifest.

Each MPI rank (or Slurm array task) takes a strided share of the rows and writes straight into one
shared memory-mapped array, so there is no gather step and no rank holds more than one image at a
time. Within a rank, `--threads` decode in a thread pool (Pillow releases the GIL while decoding).

    mpiexec -n 32 python preprocess_parallel.py --manifest manifests/chexpert.csv --out /scratch/cxr224 --size 224 --threads 4
Outputs in --out: images.npy (N, size, size) uint8, labels.npy (N, F), split.npy (0 train, 1 test, 2 valid),
pool_info.json (label names, prevalence), prep_log_<rank>.json (images/s, errors).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import max_rss_mb, rank_and_world, host
from datasets_cxr import FINDINGS


def load_one(path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        im.draft("L", (size * 2, size * 2))        # JPEG: decode at reduced scale when possible (fast path)
        im = im.convert("L")
        w, h = im.size                             # centre-crop to square, then resize
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=224); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--natural_prev", default=None, help="JSON from select_pool.py: deployment prevalence of the whole "
                    "training split (the pool is enriched with positives, so its own prevalence is wrong for calibration)")
    a = ap.parse_args()
    rank, world = rank_and_world()
    comm = None
    if world > 1 and ("OMPI_COMM_WORLD_SIZE" in os.environ or "PMI_SIZE" in os.environ):
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(a.manifest)
    if a.limit:
        m = m.iloc[:a.limit]
    n = len(m)
    if rank == 0:                                  # rank 0 creates the shared arrays
        np.lib.format.open_memmap(out / "images.npy", mode="w+", dtype=np.uint8, shape=(n, a.size, a.size)).flush()
        np.save(out / "labels.npy", m[FINDINGS].to_numpy(np.float32))
        np.save(out / "split.npy", m.split.map({"train": 0, "test": 1, "valid": 2}).to_numpy(np.int8))
        tr = m[m.split == "train"]
        info = dict(label_names=FINDINGS, n_train=int((m.split == "train").sum()), n_test=int((m.split == "test").sum()),
                    natural_prev={f: float(np.nanmean(tr[f])) for f in FINDINGS},
                    test_pos={f: int(np.nansum(m[m.split == "test"][f])) for f in FINDINGS}, source=a.manifest)
        if a.natural_prev:
            info["natural_prev"].update(json.load(open(a.natural_prev))["natural_prev"])
            info["natural_prev_source"] = a.natural_prev
        json.dump(info, open(out / "pool_info.json", "w"), indent=1)
    if comm is not None:
        comm.Barrier()
    else:
        while not (out / "pool_info.json").exists():
            time.sleep(0.5)
    imgs = np.load(out / "images.npy", mmap_mode="r+")
    mine = np.arange(rank, n, world)
    paths = m.path.to_numpy()
    errors, t0 = [], time.perf_counter()

    def work(i):
        try:
            imgs[i] = load_one(paths[i], a.size)
        except Exception as e:                     # keep going; report unreadable files
            errors.append((int(i), repr(e)[:200]))
    with ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(work, mine, chunksize=64))
    imgs.flush()
    dt = time.perf_counter() - t0
    log = dict(rank=rank, world=world, threads=a.threads, host=host(), n=int(len(mine)), seconds=dt,
               img_per_s=len(mine) / dt, errors=len(errors), first_errors=errors[:5], max_rss_mb=max_rss_mb(), size=a.size)
    json.dump(log, open(out / f"prep_log_{rank:04d}.json", "w"))
    print(json.dumps({k: log[k] for k in ("rank", "world", "threads", "n", "seconds", "img_per_s", "errors")}), flush=True)
    if comm is not None:
        comm.Barrier()


if __name__ == "__main__":
    main()
