"""Score frozen checkpoints once on held-out images, with an auditable access log.

python -m scripts.final_eval --runs runs --arms B0 B1 B2 B3 B2-noLit
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from seg import config as C
from seg import ledger
from seg.data import data_signature, load_test
from seg.decision import diagnostic_means
from seg.infer import predict_sample
from seg.metrics import evaluate
from seg.model import build_model
from scripts.selection import BASELINE, latest_test, require_complete, selected, trial


def verify(runs, records, source):
    folder = runs.joinpath(*source)
    cfg = C.load(folder / "config.yaml")
    summary = json.loads((folder / "summary.json").read_text())
    row = trial(records, source)
    signature = data_signature(cfg)
    for result in (summary, row):
        if (result["status"] != "ok" or (result["arm"], result["tag"]) != source or
                result["fingerprint"] != C.fingerprint(cfg) or result["data_signature"] != signature):
            raise ValueError(f"{folder} has inconsistent trial metadata, configuration or data")
    if summary["val_miou_mean"] != row["val_miou_mean"]:
        raise ValueError(f"{folder} validation score differs from the ledger")
    for seed in cfg["seeds"]:
        checkpoint = folder / f"weights_seed{seed}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing selected checkpoint {checkpoint}. Cannot re-create it at test time.")
    return cfg


def save_png(path, array):
    if not cv2.imwrite(str(path), array):
        raise OSError(f"Could not write {path}")


def maps(out, baseline, sample, pred, arm):
    """Native masks plus a labeled comparison panel. Colors below are BGR."""
    name, gt = sample.name, sample.mask
    save_png(out / f"{name}_pred.png", pred * np.uint8(255))
    b0 = cv2.imread(str(baseline / f"{name}_pred.png"), cv2.IMREAD_GRAYSCALE)
    if b0 is None or b0.shape != gt.shape:
        raise ValueError(f"Missing or misaligned B0 prediction for {name}")
    error = np.zeros((*gt.shape, 3), dtype=np.uint8)
    error[(gt == 1) & (pred == 0)] = (80, 90, 245)
    error[(gt == 0) & (pred == 1)] = (245, 158, 51)
    error[gt == 255] = 128
    save_png(out / f"{name}_error.png", error)
    w, h = 360, max(1, round(360 * gt.shape[0] / gt.shape[1]))
    panels = [("SEM", sample.original_image), ("Ground truth", np.where(gt == 255, 128, gt * 255).astype(np.uint8))]
    if arm != "B0":
        panels.append(("B0", b0))
    panels.extend([(arm, pred * np.uint8(255)), ("Prediction error", error)])
    canvas = np.full((h + 96, len(panels) * (w + 8) + 8, 3), 250, np.uint8)
    def label(msg, x, y):
        cv2.putText(canvas, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .62, (35, 38, 40), 1, cv2.LINE_AA)
    for i, (title, array) in enumerate(panels):
        x = i * (w + 8) + 8
        label(title, x, 26)
        tile = cv2.resize(array, (w, h), interpolation=cv2.INTER_AREA if i == 0 else cv2.INTER_NEAREST)
        canvas[38:38+h, x:x+w] = tile[..., None] if tile.ndim == 2 else tile
    label("Black = ferrite      White = martensite      Gray = ignored      Red = missed martensite      Blue = false martensite", 8, h+73)
    save_png(out / f"{name}_comparison.png", canvas)


def aggregate(per_seed):
    results = list(per_seed.values())
    def mean(vals):
        return float(np.mean(vals))
    scores = [p["miou"] for p in results]
    stats = {
        **{key.replace("val_", "test_", 1): value for key, value in diagnostic_means(results).items()},
        "test_miou_mean": mean(scores), "test_miou_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.,
        "test_frac_mae_pp": mean([p["frac_mae_pp"] for p in results]),
        "test_frac_bias_pp": mean([p["frac_bias_pp"] for p in results]),
    }
    for key in ("iou", "precision", "recall"):
        stats[f"test_{key}_per_class"] = {
            k: mean([p[key][k] for p in results]) for k in results[0][key]
        }
    fractions = []
    for group in zip(*(p["per_image"] for p in results), strict=True):
        if len({g["name"] for g in group}) != 1:
            raise ValueError("Mismatched fields between seeds")
        fractions.append({
            "name": group[0]["name"], "frac_gt": group[0]["frac_gt"],
            "frac_pred_mean": mean([g["frac_pred"] for g in group]),
            "frac_err_mean_pp": mean([g["frac_err"] for g in group]),
            "frac_mae_pp": mean([abs(g["frac_err"]) for g in group])
        })
    return stats, fractions


@torch.inference_mode()
def evaluate_checkpoints(runs, arm, source, cfg, device, out):
    test = load_test(cfg)
    n = len(cfg["data"]["classes"])
    # The complete checkpoint is on disk. Never fetch encoder initialization at test time.
    model = build_model(C.with_changes(cfg, {"model.encoder_weights": "none"}), n)
    per_seed = {}
    for seed in cfg["seeds"]:
        ckpt = torch.load(runs.joinpath(*source, f"weights_seed{seed}.pt"), map_location="cpu", weights_only=True)
        model.cpu().load_state_dict(ckpt["state"], strict=True)
        model.to(device).eval()
        seed_dir = out / f"seed_{seed}"
        seed_dir.mkdir(exist_ok=True)
        baseline = runs / "B0" / "final_test" / seed_dir.name
        preds = []
        for field in test:
            pred = predict_sample(model, field, cfg, ckpt["stats"], device, n)
            maps(seed_dir, baseline, field, pred, arm)
            preds.append(pred)
        per_seed[str(seed)] = evaluate([t.mask for t in test], preds, [t.name for t in test], n)
        del ckpt
    metrics, fractions = aggregate(per_seed)
    return metrics, {"per_seed": per_seed, "fractions_mean": fractions}


def run(runs, arms, force=False):
    runs = Path(runs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if os.environ.get("DP800_REQUIRE_CUDA") == "1" and device != "cuda":
        raise RuntimeError("DP800_REQUIRE_CUDA=1 but CUDA is unavailable")
    records = ledger.read(runs)
    require_complete(runs, records, arms)
    # Resolve all choices before touching any test masks. Always supply aligned B0 panels.
    plan = {arm: selected(runs, arm) for arm in ["B0", *arms]}
    configs = {src: verify(runs, records, src) for src in dict.fromkeys(plan.values())}
    base = configs[BASELINE]
    for src, cfg in configs.items():
        if (trial(records, src)["data_signature"] != trial(records, BASELINE)["data_signature"]
                or cfg["budget"] != base["budget"] or cfg["seeds"] != base["seeds"]):
            raise ValueError(f"Incompatible budget, seeds or data for {src}")
    for arm, source in plan.items():
        records = ledger.read(runs)
        out = runs / arm / "final_test"
        out.mkdir(parents=True, exist_ok=True)
        marker = out / "test_started.json"
        previous = marker.exists() or any(r.get("kind") in ("test_eval", "test_start") and r["arm"] == arm
                                          for r in records)
        override = bool(force and arm in arms)
        if previous and not override:
            if latest_test(records, arm, source):
                print(f"[{arm}] already evaluated. Skipping test access.")
                continue
            raise RuntimeError(f"{arm} test access already started. Inspect the ledger before using --force.")
        row = trial(records, source)
        reuse = arm != "B0" and source == BASELINE
        meta = {"arm": arm, "source_arm": source[0], "tag": source[1], "fingerprint": row["fingerprint"],
                "data_signature": row["data_signature"], "device": device,
                "forced": override, "prior_attempt": previous, "reused_baseline": reuse}
        started = time.monotonic()
        # Exclusive creation also guards against two jobs racing for the same arm.
        with marker.open("w" if override else "x") as f:
            json.dump({**meta, "start_unix": time.time()}, f, indent=2)
        ledger.append(runs, {"kind": "test_start", **meta})
        if reuse:
            ref = latest_test(records, "B0", BASELINE)
            metrics = {k: v for k, v in ref.items() if k.startswith("test_")}
            reference = json.loads((runs / "B0" / "final_test" / "test_result.json").read_text())
            details = {k: reference[k] for k in ("per_seed", "fractions_mean")}
            details["maps_from"] = "B0/final_test"
        else:
            metrics, details = evaluate_checkpoints(runs, arm, source, configs[source], device, out)
        result = {**meta, **metrics, "wall_seconds": time.monotonic() - started}
        (out / "test_result.json").write_text(json.dumps({**result, **details}, indent=2))
        ledger.append(runs, {"kind": "test_eval", **result})
        print(f"[{arm}] {'/'.join(source)} test mIoU {result['test_miou_mean']:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--force", action="store_true", help="explicitly log and repeat the named arms after an interruption")
    a = ap.parse_args()
    run(a.runs, a.arms, a.force)


if __name__ == "__main__":
    main()
