"""Download every dataset and model the project uses, with resume, checksums and extraction.

Fully automatic (public):
    python download_data.py chestmnist --dest ~/qcxr_data        # 28 px pilot data (MedMNIST, Zenodo)
    python download_data.py weights    --dest ~/weights          # DenseNet-121 trained on MIMIC-CXR (TorchXRayVision)
    python download_data.py nih        --dest ~/qcxr_data/nih    # NIH ChestX-ray14, 112,120 PNGs, ~45 GB

After a one-time sign-up (each user must accept the data-use terms; no script may skip that):
    RECOMMENDED for CheXpert: do not download the 471 GB zip at all. Use chexpert_remote.py, which streams
    only the images the study needs out of the remote zip (see its docstring).
    python download_data.py chexpert --dest ~/qcxr_data --url "<your personal CheXpert link>"   # whole zip
        1. Sign in at https://aimi.stanford.edu/datasets/chexpert-chest-x-rays, accept the Research Use
           Agreement, and copy the download link of the zip (CheXpert-v1.0.zip, 471 GB; an older 11 GB
           "small" version is no longer listed there).
        2. Pass it with --url, or set it once:  export CHEXPERT_URL="<link>"
        The script then downloads (resuming if interrupted), checks the zip, extracts it and verifies
        that train.csv and valid.csv are present. An Azure container link is copied with azcopy if installed.
    python download_data.py mimic --dest ~/qcxr_data/mimic --user <physionet username>
        Needs a credentialed PhysioNet account with the MIMIC-CXR-JPG agreement signed; prompts for password.

Every command is idempotent: finished downloads are skipped (a .done marker is written).
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

UA = {"User-Agent": "qcxr-downloader/1.0"}

CHESTMNIST = dict(urls=["https://zenodo.org/records/10519652/files/chestmnist.npz?download=1",
                        "https://raw.githubusercontent.com/rsm-13/classifying-chestMNIST/main/chestmnist.npz"],
                  md5="02c8a6516a18b556561a56cbdd36c4a8", name="chestmnist.npz")
WEIGHTS = dict(urls=["https://github.com/mlmed/torchxrayvision/releases/download/v1/"
                     "mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt"],
               md5=None, name="mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt")
# NIH ChestX-ray14: the 12 image archives from NIH's own batch_download_zips.py, with published MD5s
NIH_IMAGES = [
    ("vfk49d74nhbxq3nqjg0900w5nvkorp5c", "fe8ed0a6961412fddcbb3603c11b3698"),
    ("i28rlmbvmfjbl8p2n3ril0pptcmcu9d1", "ab07a2d7cbe6f65ddd97b4ed7bde10bf"),
    ("f1t00wrtdk94satdfb9olcolqx20z2jp", "2301d03bde4c246388bad3876965d574"),
    ("0aowwzs5lhjrceb3qp67ahp0rd1l1etg", "9f1b7f5aae01b13f4bc8e2c44a4b8ef6"),
    ("v5e3goj22zr6h8tzualxfsqlqaygfbsn", "1861f3cd0ef7734df8104f2b0309023b"),
    ("asi7ikud9jwnkrnkj99jnpfkjdes7l6l", "456b53a8b351afd92a35bc41444c58c8"),
    ("jn1b4mw4n6lnh74ovmcjb8y48h8xj07n", "1075121ea20a137b87f290d6a4a5965e"),
    ("tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j", "b61f34cec3aa69f295fbb593cbd9d443"),
    ("upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj", "442a3caa61ae9b64e61c561294d1e183"),
    ("l6nilvfa9cg3s28tqv1qc1olm3gnz54p", "09ec81c4c31e32858ad8cf965c494b74"),
    ("hhq8fkdgvcari67vfhs7ppg2w6ni4jze", "499aefc67207a5a97692424cf5dbeed5"),
    ("ioqwiy20ihqwyr8pf4c24eazhh281pbu", "dc9fda1757c2de0032b63347a7d2895c"),
]
NIH_META = "https://nihcc.app.box.com/index.php?rm=box_download_shared_file&vanity_name=ChestXray-NIHCC&file_id=f_219760887468"
MIMIC_JPG = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/"


# ------------------------------------------------------------------------------------ primitives
def md5sum(path: Path, block=1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url: str, dest: Path, md5: str | None = None, retries: int = 5, headers: dict | None = None) -> Path:
    """Stream `url` to `dest`, resuming a partial `.part` file with an HTTP Range request."""
    if dest.exists() and (md5 is None or md5sum(dest) == md5):
        print(f"  ok (cached) {dest.name}")
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={**UA, **(headers or {}), **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:              # server ignored the range: start over
                    have = 0
                total = int(r.headers.get("Content-Length", 0)) + have
                t0, done, shown = time.time(), have, -1
                tty = sys.stdout.isatty()
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b); done += len(b)
                        pctd = int(100 * done / total) if total else -1
                        if total and (tty or pctd // 5 != shown // 5):   # live line on a terminal, every 5% in batch logs
                            shown = pctd
                            rate = (done - have) / max(time.time() - t0, 1e-6) / 2 ** 20
                            print(f"{chr(13) if tty else ''}  {dest.name}: {done / 2**30:.2f} / {total / 2**30:.2f} GB ({pctd}%)  {rate:.1f} MB/s",
                                  end="" if tty else "\n", flush=True)
            if tty:
                print()
            break
        except urllib.error.HTTPError as e:               # 4xx (expired link, no access): retrying will not help
            if 400 <= e.code < 500 and e.code != 416:
                raise
            print(f"\n  attempt {attempt}/{retries} failed: {e}")
            if attempt == retries:
                raise
            time.sleep(5 * attempt)
        except Exception as e:                            # network hiccup: resume from where we stopped
            if "403" in str(e) or "401" in str(e):
                raise
            print(f"\n  attempt {attempt}/{retries} failed: {e}")
            if attempt == retries:
                raise
            time.sleep(5 * attempt)
    if md5 and md5sum(part) != md5:
        part.unlink()
        raise IOError(f"checksum mismatch for {dest.name} (deleted, rerun to retry)")
    part.rename(dest)
    return dest


def fetch_any(urls, dest, md5=None):
    last = None
    for u in urls:
        try:
            return fetch(u, dest, md5)
        except Exception as e:
            print(f"  source failed ({u.split('/')[2]}): {e}"); last = e
    raise last


def extract(archive: Path, into: Path):
    print(f"  extracting {archive.name} ...")
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            bad = z.testzip()
            if bad:
                raise IOError(f"corrupt member in zip: {bad}")
            z.extractall(into)
    else:
        with tarfile.open(archive) as t:
            try:
                t.extractall(into, filter="data")         # safe extraction (Python >= 3.9.17 / 3.10.12 / 3.11.4)
            except TypeError:                             # older Pythons have no filter argument
                t.extractall(into)


def done_marker(d: Path, name: str) -> Path:
    return d / f".{name}.done"


# ------------------------------------------------------------------------------------ datasets
def get_chestmnist(dest: Path):
    fetch_any(CHESTMNIST["urls"], dest / CHESTMNIST["name"], CHESTMNIST["md5"])


def get_weights(dest: Path):
    fetch_any(WEIGHTS["urls"], dest / WEIGHTS["name"], WEIGHTS["md5"])


def get_nih(dest: Path, keep_archives: bool):
    dest.mkdir(parents=True, exist_ok=True)
    fetch(NIH_META, dest / "Data_Entry_2017.csv")
    for k, (code, md5) in enumerate(NIH_IMAGES, 1):
        mk = done_marker(dest, f"images_{k:02d}")
        if mk.exists():
            print(f"  ok (extracted) images_{k:02d}"); continue
        arc = fetch(f"https://nihcc.box.com/shared/static/{code}.gz", dest / f"images_{k:02d}.tar.gz", md5)
        extract(arc, dest); mk.touch()
        if not keep_archives:
            arc.unlink()
    n = sum(1 for _ in (dest / "images").glob("*.png"))
    print(f"NIH ChestX-ray14: {n:,} images in {dest / 'images'}")
    # Official patient-level split (25,596 test / 86,524 train+val images): direct Box links to the two lists.
    for name, fid in (("test_list.txt", "256055473534"), ("train_val_list.txt", "256056636701")):
        if not (dest / name).exists():
            fetch(f"https://nihcc.app.box.com/index.php?rm=box_download_shared_file&vanity_name=ChestXray-NIHCC&file_id=f_{fid}",
                  dest / name)
    if not (dest / "test_list.txt").exists():
        print("  note: official train_val_list.txt / test_list.txt are not in the bulk download; datasets_cxr.py nih "
              "falls back to a patient-level split. To use the official split, download both lists from "
              "https://nihcc.app.box.com/v/ChestXray-NIHCC into", dest)


def get_chexpert(dest: Path, url: str | None, keep_archive: bool):
    url = url or os.environ.get("CHEXPERT_URL")
    root = next((dest / n for n in ("CheXpert-v1.0", "CheXpert-v1.0-small") if (dest / n / "train.csv").exists()), dest / "CheXpert-v1.0")
    if (root / "train.csv").exists() and (root / "valid.csv").exists():
        print(f"CheXpert already present at {root}"); return root
    if not url:
        sys.exit("CheXpert needs your personal download link. Sign in at "
                 "https://aimi.stanford.edu/datasets/chexpert-chest-x-rays, accept the Research Use Agreement, copy the "
                 "link of CheXpert-v1.0.zip, then rerun with --url \"<link>\" or export CHEXPERT_URL=\"<link>\".")
    dest.mkdir(parents=True, exist_ok=True)
    is_container = ".blob.core.windows.net" in url and not url.split("?")[0].endswith(".zip")
    if is_container:                                      # Azure container/folder link: copy recursively
        if not shutil.which("azcopy"):
            sys.exit("This is an Azure container link; install azcopy (https://aka.ms/downloadazcopy) and rerun.")
        subprocess.run(["azcopy", "copy", url, str(dest), "--recursive"], check=True)
        zips = list(dest.rglob("*.zip"))
        for z in zips:
            extract(z, dest)
    else:                                                 # direct link to the zip
        arc = fetch(url, dest / "CheXpert-v1.0.zip")
        extract(arc, dest)
        if not keep_archive:
            arc.unlink()
    found = next((p.parent for p in dest.rglob("train.csv") if (p.parent / "valid.csv").exists()), None)
    if not found:
        sys.exit("Download finished but train.csv/valid.csv were not found; check the link was for the CheXpert zip.")
    if found != root and not root.exists():
        found.rename(root)
    print(f"CheXpert ready at {root}")
    return root


def get_mimic(dest: Path, user: str | None):
    if not shutil.which("wget"):
        sys.exit("wget is required for PhysioNet downloads.")
    user = user or input("PhysioNet username: ")
    pw = getpass.getpass("PhysioNet password: ")
    dest.mkdir(parents=True, exist_ok=True)
    # PhysioNet's documented method: recursive wget with your credentials (resumes with -c).
    # The credentials go in a private (0600) wgetrc, never on the command line, where other users of a
    # shared login node could read them with `ps`. The file is deleted afterwards.
    import tempfile
    fd, rc = tempfile.mkstemp(prefix="wgetrc_", dir=str(Path.home()))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(f"user = {user}\npassword = {pw}\n")
        subprocess.run(["wget", f"--config={rc}", "-r", "-N", "-c", "-np", "-nH", "--cut-dirs=3",
                        "-P", str(dest), MIMIC_JPG], check=True)
    finally:
        os.remove(rc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["chestmnist", "weights", "nih", "chexpert", "mimic", "open"],
                    help="'open' = chestmnist + weights + nih")
    ap.add_argument("--dest", required=True); ap.add_argument("--url", default=None, help="CheXpert personal link")
    ap.add_argument("--user", default=None, help="PhysioNet username (mimic)")
    ap.add_argument("--keep_archives", action="store_true")
    a = ap.parse_args()
    d = Path(a.dest).expanduser()
    if a.what in ("chestmnist", "open"):
        get_chestmnist(d)
    if a.what in ("weights", "open"):
        get_weights(d)
    if a.what in ("nih", "open"):
        get_nih(d / "nih" if a.what == "open" else d, a.keep_archives)
    if a.what == "chexpert":
        get_chexpert(d, a.url, a.keep_archives)
    if a.what == "mimic":
        get_mimic(d, a.user)
