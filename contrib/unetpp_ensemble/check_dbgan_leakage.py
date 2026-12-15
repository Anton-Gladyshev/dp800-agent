"""Check whether the internal-test images appear in the paper's DBGAN training file.

merged_256_GAN.npz (1_GAN/GAN_Training_Dataset) holds 684 source/target 256x256 patches = 171 images x
4 quadrants. For every test image, each 256x256 quadrant is correlated (zero-mean, unit-variance) with
every source patch in the file. A correlation of 1.0 means the patch was in the DBGAN training data.

  python check_dbgan_leakage.py [path/to/merged_256_GAN.npz]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
npz = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "1_GAN/GAN_Training_Dataset/merged_256_GAN.npz"
TEST = json.loads((ROOT / "data/dp800/splits.json").read_text())["test"]


def norm(a):
    a = a - a.mean((-2, -1), keepdims=True)
    return a / (a.std((-2, -1), keepdims=True) + 1e-6)


src = np.load(npz)["arr_0"].astype(np.float32)
src = norm(src.mean(-1) if src.ndim == 4 else src)
print(f"{npz.name}: {len(src)} training patches")
leaked = 0
for sid in TEST:
    img = np.array(Image.open(ROOT / "data/dp800/images" / f"{sid}.png"), np.float32)[:512, :512]
    best = []
    for r in range(2):
        for c in range(2):
            q = norm(img[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256])
            best.append(float((src * q).mean((1, 2)).max()))
    hit = sum(b > 0.95 for b in best)
    leaked += hit == 4
    print(f"{sid}: quadrant max correlation {np.round(best, 3).tolist()} -> {hit}/4 quadrants in training file")
print(f"\n{leaked}/{len(TEST)} test images fully contained in the DBGAN training file")
