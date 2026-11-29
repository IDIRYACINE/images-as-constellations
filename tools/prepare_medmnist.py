#!/usr/bin/env python3
"""Download and extract the MedMNIST datasets of the paper at 224 x 224.

    python tools/prepare_medmnist.py                 # all five
    python tools/prepare_medmnist.py organsmnist     # one of them

For each dataset it
  1. downloads <flag>_224.npz via the medmnist package (installs it if absent) into ./raw/,
     verified against the package's md5;
  2. extracts it to ./data/<flag>_224/{train,val,test}/<class name>/*.png;
  3. prints the per-channel mean/std of the TRAIN split (gray replicated to three channels),
     the values in configs/constellation_<ds>.yml.

Idempotent: a verified npz is not re-downloaded, a corrupt one is replaced, an extracted split
is not re-extracted.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import re
import shutil
import subprocess
import sys
import zipfile

import numpy as np

DATASETS = ("breastmnist", "retinamnist", "dermamnist", "organsmnist", "pneumoniamnist")
RAW, DATA = "raw", "data"


def medmnist_module():
    try:
        return importlib.import_module("medmnist")
    except ImportError:
        print("medmnist package missing -- installing")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "medmnist"])
        return importlib.import_module("medmnist")


def _valid_npz(mm, flag: str, path: str) -> bool:
    """A partial download is a real file that is not a zip. Check the md5 the
    medmnist package ships when it has one, otherwise at least the zip header."""
    if not os.path.exists(path):
        return False
    want = mm.INFO[flag].get("MD5_224")
    if want:
        h = hashlib.md5()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest() == want
    return zipfile.is_zipfile(path)


def download(mm, flag: str) -> str:
    """Return the npz path, (re)downloading through medmnist if absent or corrupt."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, f"{flag}_224.npz")
    if _valid_npz(mm, flag, path):
        print(f"[{flag}] npz present and verified: {path}")
        return path
    if os.path.exists(path):
        print(f"[{flag}] npz present but CORRUPT (partial download) -- deleting and re-downloading")
        os.remove(path)
    cls = getattr(mm, mm.INFO[flag]["python_class"])
    # instantiating with download=True fetches <flag>_224.npz into root and checks its md5
    cls(split="train", download=True, size=224, root=RAW)
    assert _valid_npz(mm, flag, path), f"download of {path} failed verification; rerun"
    print(f"[{flag}] downloaded and verified {path}")
    return path


def safe_name(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", label).strip("_")


def extract(mm, flag: str, npz: str) -> tuple[int, np.ndarray, np.ndarray]:
    """Write PNGs per split/class. Return (num_classes, train mean, train std).

    Self-repairing, because ImageFolder derives the labels from this tree and a
    wrong tree is a wrong label, not an error. A split is accepted only when its
    class folders are EXACTLY this dataset's labels and each holds exactly as
    many files as the npz says. Anything else is removed and rewritten:

      - a folder that is not one of this dataset's labels is deleted. A second
        extraction under a different naming scheme (class_0, class_1, ...)
        leaves the images present twice and pushes every label index up, which
        is what happened to pneumoniamnist;
      - a split whose file counts do not match the npz is wiped and redone,
        which covers an extraction interrupted part-way.

    Only ./data/<flag>_224 is touched, and it is fully reproducible from the
    npz in ./raw, so nothing that is not regenerable is at risk.
    """
    from PIL import Image
    info = mm.INFO[flag]
    names = {int(k): safe_name(v) for k, v in info["label"].items()}
    n_cls = len(names)
    expected = set(names.values())
    out = os.path.join(DATA, f"{flag}_224")
    data = np.load(npz)
    mean = std = None

    for split in ("train", "val", "test"):
        imgs, labels = data[f"{split}_images"], data[f"{split}_labels"][:, 0].astype(int)
        if imgs.dtype != np.uint8:
            imgs = imgs.astype(np.uint8)
        if split == "train":
            x = imgs.astype(np.float64) / 255.0
            if x.ndim == 3:                       # grayscale -> the loader replicates to RGB
                m = float(x.mean()); sd = float(x.std())
                mean, std = np.array([m] * 3), np.array([sd] * 3)
            else:
                mean, std = x.mean(axis=(0, 1, 2)), x.std(axis=(0, 1, 2))
            del x

        sdir = os.path.join(out, split)
        want = {names[c]: int((labels == c).sum()) for c in range(n_cls)}

        if os.path.isdir(sdir):
            for e in os.scandir(sdir):
                if e.is_dir() and e.name not in expected:
                    print(f"[{flag}] {split}: REMOVING stale folder {e.name!r} -- "
                          f"not a {flag} label; it would shift every class index")
                    shutil.rmtree(e.path)
                elif e.is_file():
                    os.remove(e.path)             # stray marker/file, not a class
            have = {e.name: sum(1 for f in os.scandir(e.path) if f.is_file())
                    for e in os.scandir(sdir) if e.is_dir()}
            if have == want:
                print(f"[{flag}] {split}: already extracted and verified "
                      f"({len(imgs)} images, {n_cls} classes)")
                continue
            print(f"[{flag}] {split}: contents do not match the npz -- re-extracting")
            print(f"           on disk {dict(sorted(have.items()))}")
            print(f"           wanted  {dict(sorted(want.items()))}")
            shutil.rmtree(sdir)

        for name in names.values():               # every class, even if empty in this split
            os.makedirs(os.path.join(sdir, name), exist_ok=True)
        counts = np.zeros(n_cls, dtype=int)
        for i in range(len(imgs)):
            c = labels[i]
            Image.fromarray(imgs[i]).save(
                os.path.join(sdir, names[c], f"{split}_{counts[c]:05d}.png"))
            counts[c] += 1
        print(f"[{flag}] {split}: {len(imgs)} images -> {sdir}  counts {counts.tolist()}")
    data.close()

    # final agreement check
    for split in ("train", "val", "test"):
        got = sorted(e.name for e in os.scandir(os.path.join(out, split)) if e.is_dir())
        assert got == sorted(names.values()), (
            f"{flag}/{split}: class folders {got} do not match the {n_cls} MedMNIST "
            f"labels {sorted(names.values())}; delete {out} and rerun")
    print(f"[{flag}] verified: {n_cls} class folders, identical in all three splits")
    return n_cls, mean, std


def main(argv: list[str]) -> int:
    for d in (RAW, DATA):
        os.makedirs(d, exist_ok=True)
    wanted = argv or list(DATASETS)
    mm = medmnist_module()
    for flag in wanted:
        n_cls, mean, std = extract(mm, flag, download(mm, flag))
        print(f"[{flag}] {n_cls} classes, train mean {np.round(mean, 6).tolist()}, std {np.round(std, 6).tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
