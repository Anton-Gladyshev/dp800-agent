"""Small, dependency-free augmentations on uint8 grayscale images and uint8 masks."""
from __future__ import annotations

import cv2
import numpy as np

IGNORE = 255


def random_crop(img, msk, size, rng, scale_jitter=0.0):
    if scale_jitter > 0:
        f = float(np.exp(rng.uniform(-scale_jitter, scale_jitter)))
        src = max(8, int(round(size / f)))
    else:
        src = size
    h, w = img.shape
    if h < src or w < src:  # pad with ignore
        ph, pw = max(0, src - h), max(0, src - w)
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        msk = cv2.copyMakeBorder(msk, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=IGNORE)
        h, w = img.shape
    y = int(rng.integers(0, h - src + 1))
    x = int(rng.integers(0, w - src + 1))
    img, msk = img[y:y + src, x:x + src], msk[y:y + src, x:x + src]
    if src != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (size, size), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(img), np.ascontiguousarray(msk)


def apply(img, msk, a: dict, rng):
    if a.get("flip"):
        if rng.random() < 0.5:
            img, msk = img[:, ::-1], msk[:, ::-1]
        if rng.random() < 0.5:
            img, msk = img[::-1], msk[::-1]
    if a.get("rot90"):
        k = int(rng.integers(0, 4))
        img, msk = np.rot90(img, k), np.rot90(msk, k)
    img = np.ascontiguousarray(img)
    msk = np.ascontiguousarray(msk)
    bc = float(a.get("brightness_contrast", 0) or 0)
    g = float(a.get("gamma", 0) or 0)
    if bc > 0 or g > 0:
        x = img.astype(np.float32) / 255.0
        if bc > 0:
            c = 1 + rng.uniform(-bc, bc)
            b = rng.uniform(-bc, bc)
            x = (x - x.mean()) * c + x.mean() + b
        if g > 0:
            x = np.clip(x, 0, 1) ** float(np.exp(rng.uniform(-g, g)))
        img = np.clip(x * 255, 0, 255).astype(np.uint8)
    if (a.get("blur", 0) or 0) > 0 and rng.random() < a["blur"]:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    n = float(a.get("noise", 0) or 0)
    if n > 0:
        img = np.clip(img.astype(np.float32) + rng.normal(0, n * 255, img.shape), 0, 255).astype(np.uint8)
    return img, msk
