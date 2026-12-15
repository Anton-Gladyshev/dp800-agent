"""Audit training and validation pairs without reading any test pixels.

python -m scripts.inspect_data --config configs/b0.yaml
"""
import argparse
from collections import Counter

import numpy as np

from seg import config as C
from seg.data import development_pairs, read_gray, read_mask
from seg.signature import read_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/b0.yaml")
    a = ap.parse_args()
    d = C.load(a.config)["data"]
    split = read_split(d)
    selected = set(split["train"] + split["val"])
    sizes, counts = Counter(), Counter()
    training, validation = development_pairs(d)
    pairs = training + validation
    for key, ip, mp in pairs:
        if key not in selected:
            continue
        img = read_gray(ip)
        mask = read_mask(mp, d["label_map"])
        if img.shape != mask.shape:
            raise ValueError(f"{key}: image {img.shape} and mask {mask.shape} differ")
        sizes[img.shape] += 1
        counts.update({k: int(v) for k, v in enumerate(np.bincount(mask.ravel())) if v})
        selected.remove(key)
    if selected:
        raise ValueError(f"unmatched training/validation IDs: {sorted(selected)[:5]}")
    if not counts[0] or not counts[1]:
        raise ValueError("Both ferrite and martensite must be present. Check data.label_map.")
    total = sum(counts.values())
    print(f"Training and validation only: {sum(sizes.values())} pairs, native sizes {dict(sizes)}")
    for k, label in enumerate(d["classes"]):
        print(f"{label} ({k}): {counts[k]/total:.2%} of all pixels")
    print(f"ignored (255): {counts[255]/total:.2%} of all pixels")
    print("Verify phase identities visually against the source annotations before training.")


if __name__ == "__main__":
    main()
