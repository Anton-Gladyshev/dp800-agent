"""Tiny synthetic stand-in for the DP800 data (nnU-Net-like layout) for smoke tests only.

Ferrite matrix with faint grain boundaries, brighter textured martensite islands, a few dark
'damage' spots labelled 2 (mapped to ignore). Not a substitute for the real data.

python -m scripts.make_synthetic --out data/synthetic --n-train 30 --n-test 7 --size 384
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def one(rng, size):
    # martensite: thresholded smooth noise -> islands
    field = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), size / 18)
    mart = field > np.quantile(field, 1 - rng.uniform(0.2, 0.4))
    mask = mart.astype(np.uint8)
    img = np.full((size, size), 105, np.float32)
    # ferrite grain boundaries (voronoi edges)
    pts = rng.uniform(0, size, (40, 2)).astype(np.float32)
    subdiv = cv2.Subdiv2D((0, 0, size, size))
    for p in pts:
        subdiv.insert((float(p[0]), float(p[1])))
    facets, _ = subdiv.getVoronoiFacetList([])
    edges = np.zeros((size, size), np.uint8)
    for f in facets:
        cv2.polylines(edges, [f.astype(np.int32)], True, 1, 1, cv2.LINE_AA)
    img -= 25 * edges
    # martensite: brighter with lath texture
    lath = 12 * np.sin(np.add.outer(np.arange(size) * 0.9, np.arange(size) * 0.5))
    img = np.where(mart, 135 + lath, img)
    # damage spots -> label 2
    for _ in range(rng.integers(0, 4)):
        c = tuple(int(v) for v in rng.uniform(10, size - 10, 2))
        r = int(rng.integers(3, 8))
        cv2.circle(img, c, r, 30, -1)
        cv2.circle(mask, c, r, 2, -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.0) + rng.normal(0, 14, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n-train", type=int, default=30)
    ap.add_argument("--n-test", type=int, default=7)
    ap.add_argument("--size", type=int, default=384)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = Path(a.out)
    for part, n in (("Tr", a.n_train), ("Ts", a.n_test)):
        (out / f"images{part}").mkdir(parents=True, exist_ok=True)
        (out / f"labels{part}").mkdir(parents=True, exist_ok=True)
        for i in range(n):
            im, m = one(rng, a.size)
            cv2.imwrite(str(out / f"images{part}" / f"dp_{part}{i:03d}_0000.png"), im)
            cv2.imwrite(str(out / f"labels{part}" / f"dp_{part}{i:03d}.png"), m)
    print(f"wrote {a.n_train} train + {a.n_test} test pairs to {out}")


if __name__ == "__main__":
    main()
