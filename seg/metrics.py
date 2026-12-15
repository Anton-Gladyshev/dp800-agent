"""Segmentation metrics and the failure diagnostics the agent reads.

Conventions: class 0 = ferrite, 1 = martensite, 255 = ignore. All metrics use only pixels whose
ground truth is not ignore. Martensite area fraction = martensite / (ferrite + martensite) over
those pixels, in percent.
"""
from __future__ import annotations

import cv2
import numpy as np

IGNORE = 255


def confusion(gt: np.ndarray, pred: np.ndarray, n: int) -> np.ndarray:
    v = gt != IGNORE
    return np.bincount(n * gt[v].astype(np.int64) + pred[v], minlength=n * n).reshape(n, n)


def iou_from_conf(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(0) + cm.sum(1) - tp
    return np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)


def martensite_fraction(lbl: np.ndarray, valid: np.ndarray) -> float:
    n = valid.sum()
    return float(100.0 * (lbl[valid] == 1).sum() / n) if n else float("nan")


def boundary_band(gt: np.ndarray, width: int = 3) -> np.ndarray:
    # A boundary requires both phases nearby. Ignored holes do not count as ferrite.
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate((gt == 0).astype(np.uint8), kernel) & cv2.dilate((gt == 1).astype(np.uint8), kernel)
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    return cv2.dilate(edges.astype(np.uint8), k) > 0


def small_island_recall(gt: np.ndarray, pred: np.ndarray, max_area: int) -> tuple[float, int]:
    m = (gt == 1).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    # Count overlaps in one pass on the native grid rather than one scan per island.
    area = stats[1:, cv2.CC_STAT_AREA]
    overlap = np.bincount(lab[pred == 1], minlength=n)[1:]
    small = area <= max_area
    hits, tot = int((2 * overlap[small] > area[small]).sum()), int(small.sum())
    return (hits / tot if tot else float("nan")), tot


def evaluate(gts: list[np.ndarray], preds: list[np.ndarray], names: list[str], n_classes: int = 2,
             band: int = 3, small_area: int = 200) -> dict:
    if not (len(gts) == len(preds) == len(names)) or not len(gts):
        raise ValueError("expected one prediction and name per reference mask")
    cm = np.zeros((n_classes, n_classes), np.int64)
    per_image, band_err, band_n, in_err, in_n = [], 0, 0, 0, 0
    isl_hits, isl_tot = 0.0, 0
    for gt, pr, nm in zip(gts, preds, names):
        if gt.shape != pr.shape:
            raise ValueError(f"{nm}: reference {gt.shape} and prediction {pr.shape} must align")
        c = confusion(gt, pr, n_classes)
        cm += c
        valid = gt != IGNORE
        fg, fp = martensite_fraction(gt, valid), martensite_fraction(pr, valid)
        iou = iou_from_conf(c)
        per_image.append({"name": nm, "miou": float(np.nanmean(iou)), "frac_gt": fg, "frac_pred": fp,
                          "frac_err": fp - fg})
        b = boundary_band(gt, band) & valid
        wrong = (gt != pr) & valid
        band_err += wrong[b].sum(); band_n += b.sum()
        inner = valid & ~b
        in_err += wrong[inner].sum(); in_n += inner.sum()
        r, t = small_island_recall(gt, pr, small_area)
        if t:
            isl_hits += r * t; isl_tot += t
    iou = iou_from_conf(cm)
    errs = np.array([p["frac_err"] for p in per_image])
    total_err = cm.sum() - np.trace(cm)
    return {
        "miou": float(np.nanmean(iou)),
        "iou": {str(i): float(v) for i, v in enumerate(iou)},
        # A class with zero predictions or support scores zero for the corresponding ratio.
        "precision": {str(i): float(cm[i, i] / max(1, cm[:, i].sum())) for i in range(n_classes)},
        "recall": {str(i): float(cm[i, i] / max(1, cm[i, :].sum())) for i in range(n_classes)},
        "pixel_acc": float(np.trace(cm) / max(cm.sum(), 1)),
        "frac_mae_pp": float(np.mean(np.abs(errs))),
        "frac_bias_pp": float(np.mean(errs)),
        "confusion": cm.tolist(),
        "diagnostics": {
            "error_rate_boundary_band": float(band_err / band_n) if band_n else None,
            "error_rate_interior": float(in_err / max(in_n, 1)),
            "share_of_errors_in_boundary_band": float(band_err / max(total_err, 1)),
            "small_island_recall": float(isl_hits / isl_tot) if isl_tot else None,
            "n_small_islands": int(isl_tot),
            "ferrite_predicted_as_martensite": int(cm[0, 1]),
            "martensite_predicted_as_ferrite": int(cm[1, 0]),
            "worst_images": sorted(per_image, key=lambda p: p["miou"])[:3],
        },
        "per_image": per_image,
    }
