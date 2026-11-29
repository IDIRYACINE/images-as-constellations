#!/usr/bin/env python3
"""Ben Graham's fundus preprocessing (Kaggle Diabetic Retinopathy 2015) as an image-folder copy.

    out = saturate_uint8(4 * img - 4 * GaussianBlur(img, sigma) + 128)

That is src/utility/graham.py from the repository's first commit (cv2.addWeighted with weights
4 / -4, offset 128, sigmaX = 10), the preprocessing of the Head-Ablation paper's retina runs,
reimplemented without OpenCV: the blur is scipy's Gaussian with the kernel OpenCV builds for
8-bit input at this sigma (radius 3 sigma, reflect-101 border), rounded to uint8 before the
weighted sum as cv2.GaussianBlur returns it. Pixel values can differ from OpenCV's fixed-point
blur by a rounding step; the operation is the same.

    venv/bin/python tools/graham_preprocess.py data/retinamnist_224 data/retinamnist_224_graham

--kaggle follows Graham's competition code more closely: the fundus radius r is estimated per
image (half the number of middle-row pixels brighter than a tenth of the row mean), the blur is
sigma = r / 30 (his sigma 10 at radius 300), and everything outside 0.9 r is set to 128 so the
bright ring the subtraction makes at the fundus edge is removed. RetinaMNIST radii are 102-107 px,
so the images are not rescaled. Without --kaggle the output is unchanged.

    venv/bin/python tools/graham_preprocess.py --kaggle data/retinamnist_224 data/retinamnist_224_grahamk

The split/class folder tree is copied as it is; files already present are skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def graham(img: np.ndarray, sigma: float = 10.0) -> np.ndarray:
    x = img.astype(np.float64)
    blur = np.empty_like(x)
    for c in range(x.shape[2]):
        blur[..., c] = gaussian_filter(x[..., c], sigma=sigma, mode="mirror", truncate=3.0)
    blur = np.clip(np.rint(blur), 0, 255)
    return np.clip(np.rint(4 * x - 4 * blur + 128), 0, 255).astype(np.uint8)


def fundus_radius(img: np.ndarray) -> float:
    row = img[img.shape[0] // 2].astype(np.float64).sum(1)
    return float((row > row.mean() / 10).sum()) / 2


def graham_kaggle(img: np.ndarray) -> np.ndarray:
    r = fundus_radius(img)
    out = graham(img, r / 30)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    outside = (yy - h // 2) ** 2 + (xx - w // 2) ** 2 > (0.9 * r) ** 2
    out[outside] = 128
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--sigma", type=float, default=10.0)
    ap.add_argument("--kaggle", action="store_true", help="sigma = radius / 30 per image, rim masked at 0.9 radius")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"no images under {src}")
    done = 0
    for p in files:
        out = dst / p.relative_to(src)
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        img = np.asarray(Image.open(p).convert("RGB"))
        Image.fromarray(graham_kaggle(img) if a.kaggle else graham(img, a.sigma)).save(out)
        done += 1
    print(f"graham {'kaggle (radius/30, masked)' if a.kaggle else f'sigma={a.sigma}'}: {done} written, {len(files) - done} already present -> {dst}")


if __name__ == "__main__":
    main()
