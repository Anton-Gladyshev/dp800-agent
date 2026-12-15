"""Convert the raw DP800 nnU-Net PNG data into a clean benchmark.

Output: data/dp800/{images,masks}/<id>.png  (grayscale image, label mask)
        data/dp800/splits.json               (train / val / test ids)

Label encoding (from nifti_to_image.py of the original project):
  (62, 38,168) purple -> 0 ferrite
  (20,190,184) teal   -> 1 martensite
  (249,251,21) yellow -> 255 ignore ("damage")
  anything else       -> 255 ignore
"""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
RAW = ROOT / "data/raw/nnU_Net/data"
OUT = ROOT / "data/dp800"
IGNORE = 255
COLORS = {(62, 38, 168): 0, (20, 190, 184): 1}
SEED = 42
N_VAL = 20


def rgb_to_label(rgb: np.ndarray) -> np.ndarray:
    lab = np.full(rgb.shape[:2], IGNORE, np.uint8)
    for c, k in COLORS.items():
        lab[np.all(rgb == c, axis=-1)] = k
    return lab


def convert(split_dir: Path, prefix: str):
    ids = []
    for m in sorted((split_dir / "output").glob("*.png"), key=lambda p: int(p.stem)):
        img_p = split_dir / "input" / m.name
        img = np.array(Image.open(img_p).convert("L"))
        lab = rgb_to_label(np.array(Image.open(m).convert("RGB")))
        # images/masks differ by at most 1 px (512 vs 513): crop to common top-left region
        h, w = min(img.shape[0], lab.shape[0]), min(img.shape[1], lab.shape[1])
        assert max(img.shape[0], lab.shape[0]) - h <= 1 and max(img.shape[1], lab.shape[1]) - w <= 1, m
        img, lab = img[:h, :w], lab[:h, :w]
        sid = f"{prefix}{m.stem}"
        Image.fromarray(img).save(OUT / "images" / f"{sid}.png")
        Image.fromarray(lab).save(OUT / "masks" / f"{sid}.png")
        ids.append(sid)
    return ids


def main():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    trval = convert(RAW / "training", "tr")
    test = convert(RAW / "testing", "ts")
    rng = random.Random(SEED)
    shuffled = trval[:]
    rng.shuffle(shuffled)
    val = sorted(shuffled[:N_VAL], key=lambda s: int(s[2:]))
    train = sorted(shuffled[N_VAL:], key=lambda s: int(s[2:]))
    splits = {"train": train, "val": val, "test": test, "seed": SEED}
    (OUT / "splits.json").write_text(json.dumps(splits, indent=1))
    print(f"train {len(train)}  val {len(val)}  test {len(test)}")


if __name__ == "__main__":
    main()
