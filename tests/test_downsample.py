import sys, pathlib, subprocess, json
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pytest
from downsample import area_downsample

SRC = pathlib.Path(__file__).parents[1] / "src"


def test_area_downsample_is_block_mean():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(3, 224, 224), dtype=np.uint8)
    y = area_downsample(x, 28)
    assert y.shape == (3, 28, 28) and y.dtype == np.uint8
    assert y[1, 5, 7] == int(np.rint(x[1, 40:48, 56:64].astype(float).mean()))
    assert (area_downsample(np.full((1, 224, 224), 200, np.uint8), 28) == 200).all()


def test_area_downsample_rejects_bad_size():
    with pytest.raises(ValueError):
        area_downsample(np.zeros((1, 224, 200), np.uint8), 28)


def test_cli_copies_split_and_labels(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    rng = np.random.default_rng(1)
    np.save(src / "images.npy", rng.integers(0, 256, size=(10, 224, 224), dtype=np.uint8))
    np.save(src / "labels.npy", rng.integers(0, 2, size=(10, 14)))
    np.save(src / "split.npy", np.array([0] * 6 + [2] * 4))
    np.save(src / "pca64.npy", np.zeros((10, 64)))                      # derived file: must not be copied
    json.dump({"n": 10}, open(src / "pool_info.json", "w"))
    subprocess.run([sys.executable, str(SRC / "downsample.py"), "--src", str(src), "--dst", str(dst), "--chunk", "4"],
                   check=True, capture_output=True)
    img = np.load(dst / "images.npy")
    assert img.shape == (10, 28, 28)
    assert (img == area_downsample(np.load(src / "images.npy"), 28)).all()
    assert (np.load(dst / "split.npy") == np.load(src / "split.npy")).all()
    assert (np.load(dst / "labels.npy") == np.load(src / "labels.npy")).all()
    assert json.load(open(dst / "pool_info.json")) == {"n": 10}
    assert not (dst / "pca64.npy").exists()
