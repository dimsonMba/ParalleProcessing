"""Use CheXpert without downloading or storing the 471 GB zip.

The zip's table of contents sits at its end, so any member can be read with HTTP range requests.
This script picks the images the study needs from the small labels file (train_cheXbert.csv, 23 MB),
then MPI ranks each fetch their share of those JPEGs straight out of the remote zip, resize them to
224 px and write them into one shared array. Typical study subset: ~35,000 images, ~75 GB transferred,
~2 GB stored. The same code reads a local copy of the zip if you have one.

    # 1. sign in at aimi.stanford.edu, accept the agreement, download train_cheXbert.csv (23 MB),
    #    and copy the download link of CheXpert-v1.0.zip
    export CHEXPERT_ZIP_URL="<link to CheXpert-v1.0.zip>"
    # 2. pick + fetch + resize in parallel (32 ranks), study-sized subset
    mpiexec -n 32 python chexpert_remote.py --labels train_cheXbert.csv --zip "$CHEXPERT_ZIP_URL" --out /projects/$USER/chexpert224
    # or every frontal image (~190k, ~400 GB transferred, ~10 GB stored):  add --all
Outputs match preprocess_parallel.py: images.npy, labels.npy, split.npy, pool_info.json, manifest.csv,
plus the radiologist-labelled validation set as split 2.
"""
from __future__ import annotations

import argparse, io, json, os, time, urllib.request, zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from common import host, max_rss_mb, rank_and_world
from datasets_cxr import CANON, FINDINGS, _patient_split, _uncertain
from preprocess_parallel import load_one

STUDY = ["pneumothorax", "effusion", "edema", "atelectasis"]


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, with a small block cache (zipfile needs seek/read)."""

    def __init__(self, url, block=1 << 16, cache_blocks=256, retries=5):
        self.url, self.block, self.cache, self.cmax, self.retries, self.pos = url, block, OrderedDict(), cache_blocks, retries, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "qcxr/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get("Content-Range")
            if r.status != 206 or not cr:
                raise IOError("server does not support range requests; download the zip and pass its local path instead")
            self.size = int(cr.split("/")[-1])
        self.bytes_fetched = 0

    def _get(self, start, end):
        for k in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "qcxr/1.0"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    b = r.read(); self.bytes_fetched += len(b); return b
            except Exception:
                if k == self.retries - 1:
                    raise
                time.sleep(2 * (k + 1))

    def _block(self, i):
        if i in self.cache:
            self.cache.move_to_end(i); return self.cache[i]
        b = self._get(i * self.block, min((i + 1) * self.block, self.size) - 1)
        self.cache[i] = b
        if len(self.cache) > self.cmax:
            self.cache.popitem(last=False)
        return b

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n > self.block:                               # large read (an image, the zip directory): one direct request
            b = self._get(self.pos, self.pos + n - 1); self.pos += len(b); return b
        out = bytearray()
        while n > 0:
            i, o = divmod(self.pos, self.block)
            chunk = self._block(i)[o:o + n]
            out += chunk; self.pos += len(chunk); n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b)); b[:len(data)] = data; return len(data)


def open_zip(src: str) -> zipfile.ZipFile:
    if src.startswith(("http://", "https://")):
        return zipfile.ZipFile(io.BufferedReader(RangeFile(src), buffer_size=1 << 16))
    return zipfile.ZipFile(src)


def canonical(df: pd.DataFrame, uncertain: str, train: bool) -> pd.DataFrame:
    out = pd.DataFrame({"member": df["Path"], "patient_id": df["Path"].str.extract(r"(patient\d+)")[0],
                        "view": np.where(df["Frontal/Lateral"] == "Lateral", "LAT", df["AP/PA"].fillna(""))})
    for k, cols in CANON.items():
        v = df[cols["chexpert"]]
        out[k] = _uncertain(v.fillna(0.0), uncertain) if train else v.astype(float)
    return out[out.view != "LAT"]


def select(m: pd.DataFrame, a, rng) -> pd.DataFrame:
    """Study subset: up to --max_pos positives per study finding + --n_neg random others from the training
    patients, and a --n_test random test set at natural prevalence from held-out patients."""
    if a.all:
        return m
    tr, te = m[m.split == "train"], m[m.split == "test"]
    keep = set()
    for f in STUDY:
        pos = tr.index[tr[f] == 1]
        keep |= set(rng.choice(pos, min(a.max_pos, len(pos)), replace=False))
    rest = tr.index.difference(list(keep))
    keep |= set(rng.choice(rest, min(a.n_neg, len(rest)), replace=False))
    test = set(rng.choice(te.index, min(a.n_test, len(te)), replace=False))
    return pd.concat([m.loc[sorted(keep)], m.loc[sorted(test)], m[m.split == "valid"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="train_cheXbert.csv (or the original train.csv)")
    ap.add_argument("--zip", default=os.environ.get("CHEXPERT_ZIP_URL"), help="URL or local path of CheXpert-v1.0.zip")
    ap.add_argument("--out", required=True); ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--uncertain", choices=["zeros", "ones", "ignore"], default="zeros")
    ap.add_argument("--max_pos", type=int, default=3000); ap.add_argument("--n_neg", type=int, default=20000)
    ap.add_argument("--n_test", type=int, default=10000); ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--all", action="store_true", help="every frontal image instead of the study subset")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not a.zip:
        raise SystemExit("give --zip <URL or path> or export CHEXPERT_ZIP_URL")
    rank, world = rank_and_world(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    comm = None
    if world > 1 and ("OMPI_COMM_WORLD_SIZE" in os.environ or "PMI_SIZE" in os.environ):
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    t0 = time.perf_counter()
    z = open_zip(a.zip)
    names = {n.split("/", 1)[-1]: n for n in z.namelist()}          # 'train/patient…/view1_frontal.jpg' -> member

    if rank == 0:                                     # build the manifest once
        tr = canonical(pd.read_csv(a.labels), a.uncertain, train=True)
        tr["split"] = _patient_split(tr.patient_id, a.test_frac, a.seed)
        vkey = next((k for k in names if k.endswith("valid.csv")), None)
        parts = [tr]
        if vkey:                                       # radiologist-labelled validation set, read from the zip
            va = canonical(pd.read_csv(io.BytesIO(z.read(names[vkey]))), a.uncertain, train=False); va["split"] = "valid"
            parts.append(va)
        m = pd.concat(parts, ignore_index=True)
        m["member"] = m.member.map(lambda p: names.get(p.split("/", 1)[-1]))
        missing = int(m.member.isna().sum()); m = m.dropna(subset=["member"]).reset_index(drop=True)
        m = select(m, a, np.random.default_rng(a.seed)).reset_index(drop=True)
        m.to_csv(out / "manifest.csv", index=False)
        np.lib.format.open_memmap(out / "images.npy", mode="w+", dtype=np.uint8, shape=(len(m), a.size, a.size)).flush()
        np.save(out / "labels.npy", m[FINDINGS].to_numpy(np.float32))
        np.save(out / "split.npy", m.split.map({"train": 0, "test": 1, "valid": 2}).to_numpy(np.int8))
        trm = m[m.split == "train"]
        json.dump(dict(label_names=FINDINGS, n_train=int((m.split == "train").sum()), n_test=int((m.split == "test").sum()),
                       n_valid=int((m.split == "valid").sum()), natural_prev={f: float(np.nanmean(tr[tr.split == "train"][f])) for f in FINDINGS},
                       test_pos={f: int(np.nansum(m[m.split == "test"][f])) for f in FINDINGS}, missing_in_zip=missing,
                       source=str(a.zip).split("?")[0], subset="all" if a.all else dict(max_pos=a.max_pos, n_neg=a.n_neg, n_test=a.n_test)),
                  open(out / "pool_info.json", "w"), indent=1)
        print(f"manifest: {len(m):,} images ({missing} label rows had no file in the zip)", flush=True)
    if comm is not None:
        comm.Barrier()
    else:
        while not (out / "pool_info.json").exists():
            time.sleep(0.5)
    m = pd.read_csv(out / "manifest.csv"); imgs = np.load(out / "images.npy", mmap_mode="r+")
    mine = np.arange(rank, len(m), world); errors = []
    t1 = time.perf_counter()
    for k, i in enumerate(mine):
        try:
            imgs[i] = load_one(io.BytesIO(z.read(m.member[i])), a.size)
        except Exception as e:
            errors.append((int(i), repr(e)[:160]))
        if rank == 0 and k % 500 == 0:
            print(f"  rank 0: {k:,}/{len(mine):,} images", flush=True)
    imgs.flush()
    dt = time.perf_counter() - t1
    fetched = getattr(getattr(z.fp, "raw", None), "bytes_fetched", None)
    log = dict(rank=rank, world=world, host=host(), n=int(len(mine)), seconds=dt, img_per_s=len(mine) / max(dt, 1e-9),
               gb_fetched=(fetched / 2 ** 30 if fetched else None), errors=len(errors), first_errors=errors[:5], max_rss_mb=max_rss_mb())
    json.dump(log, open(out / f"fetch_log_{rank:04d}.json", "w"))
    print(json.dumps({k: log[k] for k in ("rank", "n", "seconds", "img_per_s", "gb_fetched", "errors")}), flush=True)
    if comm is not None:
        comm.Barrier()


if __name__ == "__main__":
    main()
