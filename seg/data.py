"""Loading image/mask pairs, the split, preprocessing and the training crop sampler."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import augment
from .signature import data_signature, read_split

IGNORE = 255
IMG_EXT = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")


def _index(directory: Path, masks: dict | None = None) -> dict[str, Path]:
    result = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMG_EXT:
            continue
        key = path.stem
        # A four-digit number can be a field ID. Strip only channel 0 on
        # images when it resolves to an actual mask (never modify mask IDs).
        if masks is not None and key.endswith("_0000") and key[:-5] in masks:
            if key in masks:
                raise ValueError(f"ambiguous mask for {path}")
            key = key[:-5]
        if key in result:
            raise ValueError(f"duplicate pair ID {key}: {result[key]} and {path}")
        result[key] = path
    return result


def find_pairs(root: Path, images: str, masks: str) -> list[tuple[str, Path, Path]]:
    idir, mdir = root / images, root / masks
    if not idir.is_dir() or not mdir.is_dir():
        raise FileNotFoundError(f"missing {idir} or {mdir}; run scripts/inspect_data.py and fix data.* in the config")
    msks = _index(mdir)
    imgs = _index(idir, msks)
    common = sorted(set(imgs) & set(msks))
    if not common:
        raise RuntimeError(f"no matching image/mask stems in {idir} and {mdir}")
    unmatched = (set(imgs) ^ set(msks))
    if unmatched:
        raise ValueError(f"{len(unmatched)} files without a partner, e.g. {sorted(unmatched)[:3]}")
    return [(s, imgs[s], msks[s]) for s in common]


def development_pairs(d):
    """Optional pre-separated validation directory. Duplicate IDs remain ambiguous."""
    root = Path(d["root"])
    training = find_pairs(root, **d["train_pool"])
    validation = find_pairs(root, **d["val_pool"]) if d.get("val_pool") else []
    overlap = {s for s, _, _ in training} & {s for s, _, _ in validation}
    if overlap:
        raise ValueError(f"duplicate IDs across train and validation folders: {sorted(overlap)[:5]}")
    return training, validation


def read_gray(p: Path) -> np.ndarray:
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise IOError(p)
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if im.dtype != np.uint8:  # 16-bit SEM -> 8-bit by percentile stretch
        lo, hi = np.percentile(im, (0.5, 99.5))
        im = np.clip((im.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return im


def read_mask(p: Path, label_map: dict) -> np.ndarray:
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise IOError(p)
    if raw.ndim == 3:
        if raw.shape[-1] != 3 or not (raw == raw[..., :1]).all():
            raise ValueError(f"{p}: expected a single-channel class-ID mask, not a color map")
        raw = raw[..., 0]
    if raw.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"{p}: expected uint8 or uint16 mask, got {raw.dtype}")
    lut = np.full(65536, -1, np.int16)
    for k, v in label_map.items():
        if not str(k).isdigit() or int(k) >= len(lut) or type(v) is not int or v not in (0, 1, IGNORE):
            raise ValueError(f"invalid label map entry {k!r} -> {v!r}")
        if lut[int(k)] != -1:
            raise ValueError(f"duplicate mapping for label {k}")
        lut[int(k)] = v
    out = lut[raw]
    if (out < 0).any():
        raise ValueError(f"{p}: unmapped labels {np.unique(raw[out < 0]).tolist()[:10]}")
    if not (out != IGNORE).any():
        raise ValueError(f"{p}: all pixels are ignored")
    return out.astype(np.uint8)


@dataclass
class Sample:
    name: str
    image: np.ndarray  # uint8 HxW, preprocessed (scaled, optional CLAHE)
    mask: np.ndarray   # training grid for train, native grid for validation/test
    original_image: np.ndarray | None = None  # native grayscale for visual comparisons


def preprocess(img: np.ndarray, mask: np.ndarray | None, cfg: dict):
    s = float(cfg["input"]["scale"])
    if s != 1.0:
        h, w = img.shape
        size = (max(1, round(w * s)), max(1, round(h * s)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        if mask is not None:
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    if cfg["input"].get("clahe"):
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return img, mask


def load_split(cfg: dict) -> dict[str, list[Sample]]:
    """Returns {'train': [...], 'val': [...]} (test is loaded only by final_eval)."""
    d = cfg["data"]
    split = read_split(d)
    training, validation = development_pairs(d)
    out = {}
    for part in ("train", "val"):
        source = validation if validation and part == "val" else training
        pool = {s: (ip, mp) for s, ip, mp in source}
        missing = set(split[part]) - set(pool)
        if missing:
            raise ValueError(f"{part} split contains unavailable IDs: {sorted(missing)[:5]}")
        out[part] = [_load(s, *pool[s], cfg, training=part == "train") for s in split[part]]
        for label in (0, 1):
            if not any((s.mask == label).any() for s in out[part]):
                raise ValueError(f"no class {label} pixels in {part}; check label_map and input.scale")
    if cfg.get("extra_data"):
        out["train_extra"] = load_extra(cfg)
    if cfg.get("synthetic"):  # procedural DP micrographs, training only
        from . import synth
        pool = synth.generate(cfg["synthetic"], out["train"], Sample, float(cfg["input"]["scale"]))
        out.setdefault("train_extra", []).append((pool, float(cfg["synthetic"]["fraction"])))
    return out


def _area_weights(samples: list[Sample]) -> np.ndarray:
    areas = np.array([s.image.size for s in samples], np.float64)
    return areas / areas.sum()


EXTERNAL_ROOT = "data/external"


def _safe_rel(path: str, what: str) -> str:
    p = str(path).replace("\\", "/").strip("/")
    if not p or p.startswith(("/", "~")) or any(part in ("", ".", "..") for part in p.split("/")):
        raise ValueError(f"extra_data {what} must be a simple relative path, got {path!r}")
    return p


def _matching_pairs(idir: Path, mdir: Path) -> list[tuple[str, Path, Path]]:
    """External datasets often split images over several folders: keep the stems present in both."""
    if not idir.is_dir() or not mdir.is_dir():
        raise FileNotFoundError(f"missing {idir} or {mdir}")
    msks = _index(mdir)
    imgs = _index(idir, msks)
    common = sorted(set(imgs) & set(msks))
    if not common:
        raise RuntimeError(f"no matching image/mask stems in {idir} and {mdir}")
    return [(s, imgs[s], msks[s]) for s in common]


def load_extra(cfg: dict) -> list[tuple[list[Sample], float]]:
    """External open datasets used for TRAINING ONLY. Validation and test always stay DP800.

    Each entry: {root: data/external/<resource folder>, images: rel dir, masks: rel dir,
    label_map: {raw: 0|1|255}, fraction: share of training crops, scale: optional input scale}."""
    pools = []
    base = Path(os.environ.get("DP800_RESOURCE_DIR") or EXTERNAL_ROOT)
    for i, e in enumerate(cfg.get("extra_data") or []):
        root = _safe_rel(e["root"], "root")
        if not root.startswith(EXTERNAL_ROOT + "/"):
            raise ValueError(f"extra_data[{i}].root must be inside {EXTERNAL_ROOT}")
        folder = base / root[len(EXTERNAL_ROOT) + 1:]
        pairs = _matching_pairs(folder / _safe_rel(e["images"], "images"), folder / _safe_rel(e["masks"], "masks"))
        local = {**cfg, "input": {**cfg["input"], "scale": e.get("scale", cfg["input"]["scale"])},
                 "data": {**cfg["data"], "label_map": {str(k): v for k, v in e["label_map"].items()}}}
        samples = []
        for name, ip, mp in pairs[:int(e.get("max_images", 2000))]:
            samples.append(_load(f"x{i}:{name}", ip, mp, local, training=True))
        if not samples:
            raise ValueError(f"extra_data[{i}] has no usable image/mask pairs")
        pools.append((samples, float(e["fraction"])))
    return pools


def load_test(cfg: dict) -> list[Sample]:
    d = cfg["data"]
    root = Path(d["root"])
    split = read_split(d)
    pairs = {s: (ip, mp) for s, ip, mp in find_pairs(root, d["test"]["images"], d["test"]["masks"])}
    return [_load(s, *pairs[s], cfg) for s in split["test"]]


def _load(name, ip, mp, cfg, training=False) -> Sample:
    original, mask = read_gray(ip), read_mask(mp, cfg["data"]["label_map"])
    if original.shape != mask.shape:
        raise ValueError(f"{name}: mismatched image {original.shape} and mask {mask.shape}")
    if training:
        img, target = preprocess(original, mask, cfg)
        return Sample(name, img, target)
    img, _ = preprocess(original, None, cfg)
    return Sample(name, img, mask, original)


def normalize(img: np.ndarray, mode: str, stats: tuple[float, float] | None = None) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    if mode == "per_image":
        x = (x - x.mean()) / (x.std() + 1e-6)
    elif mode == "dataset":
        m, s = stats
        x = (x - m) / (s + 1e-6)
    return x


def dataset_stats(samples: list[Sample]) -> tuple[float, float]:
    v = np.concatenate([s.image.ravel()[::17] for s in samples]).astype(np.float32) / 255.0
    return float(v.mean()), float(v.std())


class CropSampler:
    """Infinite random crops with augmentation; yields (C,H,W) float32 and (H,W) int64.

    Optional extra pools [(samples, fraction), ...] are drawn with the given probability.
    Without extra pools the random stream is identical to the original sampler."""

    def __init__(self, samples: list[Sample], cfg: dict, stats, rng: np.random.Generator, extra=None):
        self.samples, self.cfg, self.stats, self.rng = samples, cfg, stats, rng
        self.crop = int(cfg["input"]["crop"])
        self.p = _area_weights(samples)  # sample images proportional to area
        self.extra = [(pool, float(f), _area_weights(pool)) for pool, f in (extra or []) if pool]
        if sum(f for _, f, _ in self.extra) >= 1.0:
            raise ValueError("extra data fractions must sum to less than 1")

    def _pick(self):
        if self.extra:
            u, edge = self.rng.random(), 0.0
            for pool, frac, p in self.extra:
                edge += frac
                if u < edge:
                    return pool[self.rng.choice(len(pool), p=p)]
        return self.samples[self.rng.choice(len(self.samples), p=self.p)]

    def one(self):
        s = self._pick()
        img, msk = augment.random_crop(s.image, s.mask, self.crop, self.rng, self.cfg["aug"].get("scale_jitter", 0.0))
        img, msk = augment.apply(img, msk, self.cfg["aug"], self.rng)
        x = normalize(img, self.cfg["input"]["normalize"], self.stats)
        return np.repeat(x[None], 3, 0), msk.astype(np.int64)

    def batch(self, n: int):
        xs, ys = zip(*(self.one() for _ in range(n)))
        return np.stack(xs), np.stack(ys)
