"""Procedural dual-phase (ferrite/martensite) micrographs with exact masks, for TRAINING ONLY.

The agent chooses the method and its parameters from the literature it retrieves (Valency), through the
`synthetic` config key. Geometry follows tessellation-based DP microstructure generators: ferrite grains
from a Voronoi tessellation with log-normal size variation, martensite placed at random, along grain
boundaries / triple junctions, or in bands. Rendering is either procedural (grain-wise ferrite shading,
etched boundaries, bright textured martensite) or texture transfer from real DP800 training images.
Optionally (style: cyclegan) each render is translated to the look of the real DP800 SEM images by an
unpaired CycleGAN (seg/style.py, arXiv 2602.01710) while the exact mask is kept; a label-consistency guard
drops translated images whose bright-phase fraction no longer matches the mask.
Generation is deterministic in the parameters, so a configuration always yields the same images.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

PLACEMENTS = ("random", "boundary", "banded", "mixed")
TEXTURES = ("procedural", "real_patches")
STYLES = ("none", "cyclegan")
# Style keys never enter the RNG seed, so style "none" gives exactly the images of earlier versions
# and style "cyclegan" translates exactly the same renders.
STYLE_KEYS = ("style", "style_weights", "style_max_fraction_gap")
STYLE_WEIGHTS_DEFAULT = "style/cyclegan.pt"  # relative to DP800_RESOURCE_DIR (default data/external)
# Sizes are in NATIVE image pixels (like the DP800 micrographs) and are scaled by input.scale.
DEFAULTS = {"n_images": 200, "size": 1536, "martensite_fraction": [0.18, 0.4], "grain_size_px": 160,
            "island_size_px": 26, "placement": "boundary", "texture": "real_patches",
            "noise": 0.03, "blur": 0.8, "style": "none", "style_max_fraction_gap": 0.08}


def params_with_defaults(p: dict) -> dict:
    out = {**DEFAULTS, **{k: v for k, v in (p or {}).items() if k != "fraction"}}
    lo, hi = out["martensite_fraction"]
    out["martensite_fraction"] = [float(lo), float(hi)]
    return out


def _seed(p: dict) -> int:
    p = {k: v for k, v in p.items() if k not in STYLE_KEYS}
    return int(hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:8], 16)


def _voronoi(size: int, grain: float, rng) -> np.ndarray:
    """Grain labels. Seed density varies smoothly so grain sizes are roughly log-normal."""
    n = max(4, int(size * size / (grain * grain)))
    density = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), size / 6)
    density = np.exp(0.6 * density / (density.std() + 1e-6))
    prob = (density / density.sum()).ravel()
    idx = rng.choice(size * size, size=n, replace=False, p=prob)
    seeds = np.full((size, size), 255, np.uint8)
    seeds.flat[idx] = 0
    _, labels = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    return labels


def _boundaries(labels: np.ndarray) -> np.ndarray:
    b = np.zeros(labels.shape, bool)
    b[:-1] |= labels[:-1] != labels[1:]
    b[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return b


def _martensite(labels, boundary, frac, island, placement, rng) -> np.ndarray:
    size = labels.shape[0]
    field = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), max(island / 4, 1))
    field /= field.std() + 1e-6
    if placement == "mixed":
        placement = rng.choice(["random", "boundary", "banded"])
    if placement in ("boundary", "banded"):
        dist = cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, 3)
        # Triple junctions get the strongest pull: count distinct grains in a small window.
        k = np.ones((5, 5), np.uint8)
        junction = (cv2.dilate(labels.astype(np.float32), k) != cv2.erode(labels.astype(np.float32), k))
        pull = cv2.GaussianBlur(np.exp(-dist / max(island, 1)) + 1.5 * junction.astype(np.float32), (0, 0), island / 3)
        field += 1.2 * pull / (pull.std() + 1e-6)
    if placement == "banded":
        period = rng.uniform(4, 8) * island
        warp = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), 4 * period)
        y = np.arange(size, dtype=np.float32)[:, None] + 0.3 * period * warp / (warp.std() + 1e-6)
        field += 1.2 * np.cos(2 * np.pi * y / period + rng.uniform(0, 2 * np.pi))
    return (field > np.quantile(field, 1 - frac)).astype(np.uint8)


def _phase_texture(samples, phase: int, size: int, rng) -> np.ndarray:
    """A real-image texture of one phase: a random training crop with the other phase inpainted away."""
    for _ in range(20):
        s = samples[rng.integers(len(samples))]
        h, w = s.image.shape
        if h < 32 or w < 32:
            continue
        y, x = rng.integers(0, max(h - size, 0) + 1), rng.integers(0, max(w - size, 0) + 1)
        img = s.image[y:y + size, x:x + size]
        msk = s.mask[y:y + size, x:x + size]
        if img.shape != (size, size):
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
            msk = cv2.resize(msk, (size, size), interpolation=cv2.INTER_NEAREST)
        own = msk == phase
        if own.mean() < 0.5:  # need mostly this phase, or the fill is a smear
            continue
        other = cv2.dilate((~own).astype(np.uint8), np.ones((7, 7), np.uint8))
        small = 2
        fill = cv2.inpaint(cv2.resize(img, (size // small, size // small), interpolation=cv2.INTER_AREA),
                           cv2.resize(other, (size // small, size // small), interpolation=cv2.INTER_NEAREST),
                           5, cv2.INPAINT_TELEA)
        fill = cv2.resize(fill, (size, size), interpolation=cv2.INTER_LINEAR)
        return np.where(other == 0, img, fill)
    return None


def _stats(samples):
    f, m = [], []
    for s in samples[:40]:
        f.append(s.image[s.mask == 0][::13])
        m.append(s.image[s.mask == 1][::13])
    f, m = np.concatenate(f).astype(np.float32), np.concatenate(m).astype(np.float32)
    return (f.mean(), f.std()), (m.mean(), m.std())


def render(labels, boundary, mask, p, samples, rng) -> np.ndarray:
    size = labels.shape[0]
    (fm, fs), (mm, ms) = _stats(samples)
    def smooth(sigma):
        f = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), sigma)
        return f / (f.std() + 1e-6)
    # Martensite in Nital-etched SEM is bright and smooth with soft shading; ferrite grains differ slightly.
    offs = rng.normal(0, 0.25 * fs, labels.max() + 1).astype(np.float32)
    ferr = fm + offs[labels] + 0.3 * fs * smooth(size / 12)
    mart = mm + 0.5 * ms * smooth(float(p["island_size_px"]) / 2 + 2) + 0.15 * ms * smooth(1.0)
    real_f = _phase_texture(samples, 0, size, rng) if p["texture"] == "real_patches" else None
    tex = [real_f if real_f is not None else ferr, mart]
    img = np.where(mask == 1, tex[1], tex[0]).astype(np.float32)
    # Etched ferrite grain boundaries are thin dark lines; martensite rims are slightly brighter.
    edge = cv2.GaussianBlur((boundary & (mask == 0)).astype(np.float32), (0, 0), 0.7)
    img -= 0.6 * fs * edge / (edge.max() + 1e-6)
    rim = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)
    img += 0.3 * ms * cv2.GaussianBlur(rim, (0, 0), 1.0)
    if p["blur"] > 0:
        img = cv2.GaussianBlur(img, (0, 0), float(p["blur"]))
    img += rng.normal(0, float(p["noise"]) * 255, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def style_weights_path(p: dict) -> Path:
    """DP800_STYLE_WEIGHTS if set, else `style_weights` relative to DP800_RESOURCE_DIR."""
    env = os.environ.get("DP800_STYLE_WEIGHTS")
    if env:
        return Path(env)
    rel = str(p.get("style_weights") or STYLE_WEIGHTS_DEFAULT).replace("\\", "/").strip("/")
    if rel.startswith("~") or any(part in ("", ".", "..") for part in rel.split("/")):
        raise ValueError(f"style_weights must be a simple relative path, got {rel!r}")
    return Path(os.environ.get("DP800_RESOURCE_DIR") or "data/external") / rel


_TRANSLATORS: dict = {}


def _style_translator(p: dict):
    """A function uint8 image -> uint8 image (the generator is cached per weights file)."""
    path = style_weights_path(p)
    if not path.is_file():
        raise FileNotFoundError(f"synthetic.style=cyclegan needs the generator weights at {path} "
                                "(train them with scripts/train_style.py or set DP800_STYLE_WEIGHTS)")
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if key not in _TRANSLATORS:
        import torch
        from . import style
        gen = style.load(path, "cuda" if torch.cuda.is_available() else "cpu")
        _TRANSLATORS.clear()
        _TRANSLATORS[key] = lambda img: style.translate(gen, img)
    return _TRANSLATORS[key]


def bright_fraction(img: np.ndarray) -> float:
    """Martensite (bright phase) fraction estimated by Otsu thresholding of a lightly smoothed image."""
    sm = cv2.GaussianBlur(img, (0, 0), 1.0)
    t, _ = cv2.threshold(sm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float((sm > t).mean())


def label_consistent(img: np.ndarray, mask: np.ndarray, max_gap: float) -> tuple[bool, float]:
    """Label-consistency guard: Otsu bright fraction of the image vs the mask's martensite fraction."""
    est = bright_fraction(img)
    valid = mask != 255
    frac = float((mask[valid] == 1).mean()) if valid.any() else 0.0
    return abs(est - frac) <= max_gap, est


def generate(params: dict, train_samples, sample_cls, scale: float = 1.0):
    """Return synthetic Samples (image at model input scale, exact 0/1 mask)."""
    p = params_with_defaults(params)
    if p["style"] not in STYLES:
        raise ValueError(f"synthetic.style must be one of {STYLES}, got {p['style']!r}")
    translator = _style_translator(p) if p["style"] == "cyclegan" else None
    max_gap, dropped = float(p["style_max_fraction_gap"]), 0
    rng = np.random.default_rng(_seed({**p, "scale": scale}))
    out = []
    size = max(64, int(round(p["size"] * scale)))
    grain, island = float(p["grain_size_px"]) * scale, float(p["island_size_px"]) * scale
    for i in range(int(p["n_images"])):
        frac = rng.uniform(*p["martensite_fraction"])
        labels = _voronoi(size, max(grain, 4.0), rng)
        boundary = _boundaries(labels)
        mask = _martensite(labels, boundary, frac, max(island, 1.0), p["placement"], rng)
        img = render(labels, boundary, mask, p, train_samples, rng)
        if translator is not None:
            img = translator(img)
            if not label_consistent(img, mask, max_gap)[0]:
                dropped += 1
                continue
        out.append(sample_cls(f"synth{i:04d}", img, mask))
    if translator is not None:
        print(f"[synth] cyclegan style: dropped {dropped} of {int(p['n_images'])} translated images "
              f"(bright-fraction gap > {max_gap}); kept {len(out)}", flush=True)
    return out


def train_statistics(samples, scale: float = 1.0) -> dict:
    """Martensite fraction and a typical island size (native pixels) of the real training set."""
    fr = [float((s.mask == 1).sum()) / max(int((s.mask != 255).sum()), 1) for s in samples]
    sizes = []
    for s in samples[:40]:
        n, _, st, _ = cv2.connectedComponentsWithStats((s.mask == 1).astype(np.uint8), 8)
        sizes += [float(np.sqrt(a)) for a in st[1:, cv2.CC_STAT_AREA] if a >= 4]
    return {"martensite_fraction_mean": round(float(np.mean(fr)), 3),
            "martensite_fraction_p10_p90": [round(float(np.percentile(fr, 10)), 3), round(float(np.percentile(fr, 90)), 3)],
            "island_size_px_median": round(float(np.median(sizes)) / scale, 1) if sizes else None}
