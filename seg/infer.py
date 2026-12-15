"""Sliding-window inference with optional TTA and island clean-up."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .data import normalize


def _windows(n: int, tile: int, step: int) -> list[int]:
    if n <= tile:
        return [0]
    xs = list(range(0, n - tile + 1, step))
    if xs[-1] != n - tile:
        xs.append(n - tile)
    return xs


@torch.no_grad()
def predict_probs(model, img: np.ndarray, cfg: dict, stats, device, n_classes: int) -> np.ndarray:
    inf = cfg["infer"]
    tile = int(inf["tile"])
    step = max(1, int(tile * (1 - float(inf["overlap"]))))
    x = normalize(img, cfg["input"]["normalize"], stats)
    h, w = x.shape
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph or pw:
        x = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
    H, W = x.shape
    acc = np.zeros((n_classes, H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    tta = inf.get("tta", "none")
    for y0 in _windows(H, tile, step):
        for x0 in _windows(W, tile, step):
            patch = torch.from_numpy(np.ascontiguousarray(x[y0:y0 + tile, x0:x0 + tile]))[None, None]
            patch = patch.repeat(1, 3, 1, 1).to(device)
            acc[:, y0:y0 + tile, x0:x0 + tile] += _tta(model, patch, tta)[0].cpu().numpy()
            cnt[y0:y0 + tile, x0:x0 + tile] += 1
    return (acc / cnt)[:, :h, :w]


def _tta(model, x, mode):
    def f(t):
        return torch.softmax(model(t).float(), 1)
    if mode == "none":
        return f(x)
    outs = [f(x), f(x.flip(-1)).flip(-1), f(x.flip(-2)).flip(-2)]
    if mode == "flip_rot":
        outs.append(torch.rot90(f(torch.rot90(x, 1, (2, 3))), -1, (2, 3)))
    return sum(outs) / len(outs)


def postprocess(lbl: np.ndarray, min_px: int) -> np.ndarray:
    """Remove martensite islands and ferrite holes smaller than min_px (binary 2-class case)."""
    if min_px <= 0:
        return lbl
    out = lbl.copy()
    for cls, other in ((1, 0), (0, 1)):
        n, lab, stats, _ = cv2.connectedComponentsWithStats((out == cls).astype(np.uint8), connectivity=8)
        small = np.where(stats[:, cv2.CC_STAT_AREA] < min_px)[0]
        small = small[small > 0]
        if len(small):
            out[np.isin(lab, small)] = other
    return out


def predict(model, img, cfg, stats, device, n_classes) -> np.ndarray:
    p = predict_probs(model, img, cfg, stats, device, n_classes)
    return postprocess(p.argmax(0).astype(np.uint8), int(cfg["infer"].get("min_island_px", 0)))


def predict_sample(model, sample, cfg, stats, device, n_classes) -> np.ndarray:
    """Interpolate probabilities onto the fixed native grid before class selection."""
    p = predict_probs(model, sample.image, cfg, stats, device, n_classes)
    if p.shape[1:] != sample.mask.shape:
        h, w = sample.mask.shape
        p = np.stack([cv2.resize(ch, (w, h), interpolation=cv2.INTER_LINEAR) for ch in p])
    # Apply the same area criterion in native pixels at every input scale.
    return postprocess(p.argmax(0).astype(np.uint8), int(cfg["infer"].get("min_island_px", 0)))
