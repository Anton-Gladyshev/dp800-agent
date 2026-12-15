"""Replot all three architectures on the same validation fields. Test data stay locked."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from seg import config as C
from seg.data import _load, find_pairs
from seg.execution import check_result, request_identity
from seg.infer import predict_sample
from seg.metrics import evaluate
from seg.model import build_model
from seg.signature import data_signature, read_split


MODELS = [("B0", "baseline", "Unet", "U-Net"), ("B1", "unetpp", "UnetPlusPlus", "U-Net++"),
          ("B1", "attention_unet", "AttentionUnet", "Attention U-Net")]


def plot(path, field, seed, native, gt, outputs, synthetic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    # Display only, no interpolation in the numerical metric calculations.
    fig, axes = plt.subplots(2, 4, figsize=(15.4, 8.5), facecolor="#f7f8fa")
    fig.subplots_adjust(left=.025, right=.975, top=.855, bottom=.10, hspace=.34, wspace=.06)
    label = "Synthetic validation" if synthetic else "DP800 validation"
    fig.text(.025, .945, f"{label}     /     {field}", fontsize=18, weight="bold", color="#163145")
    fig.text(.025, .899, f"Seed {seed}     •     Each prediction uses its best validation checkpoint. "
             "Area error is predicted minus reference martensite, in percentage points.", fontsize=10, color="#395469")
    for ax in axes.ravel():
        ax.set_axis_off()
    bg, fg, ignore = "#102736", "#f7ba56", "#969fa6"
    miss, false = "#ed684c", "#43bacc"
    def color(h):
        return tuple(bytes.fromhex(h[1:]))
    def show(ax, array, head, gray=False):
        # Bound the render buffer for large SEM images.
        h, w = array.shape[:2]
        if max(h, w) > 1600:
            s = 1600 / max(h, w)
            array = cv2.resize(array, (round(w*s), round(h*s)),
                               interpolation=cv2.INTER_AREA if gray else cv2.INTER_NEAREST)
        ax.imshow(array, cmap="gray" if gray else None, interpolation="nearest")
        ax.set_title(head, loc="left", fontsize=11, weight="bold", color="#163145", pad=6)
    def phase(mask):
        return np.asarray([color(bg), color(fg), color(ignore)], np.uint8)[np.where(gt == 255, 2, mask)]
    show(axes[0, 0], native, "Input SEM" if not synthetic else "Synthetic input", True)
    frac = 100 * (gt == 1).sum() / (gt != 255).sum()
    show(axes[1, 0], phase(gt), f"Reference    {frac:.1f}% martensite")
    for i, (name, pred) in enumerate(outputs, 1):
        m = evaluate([gt], [pred], [field])
        err = m["per_image"][0]["frac_err"]
        show(axes[0, i], phase(pred), f"{name}    mIoU {m['miou']:.3f}")
        error = np.empty((*gt.shape, 3), dtype=np.uint8)
        error[:] = color(bg)
        error[(gt == 1) & (pred == 0)] = color(miss)
        error[(gt == 0) & (pred == 1)] = color(false)
        error[gt == 255] = color(ignore)
        show(axes[1, i], error, f"Errors    {err:+.2f} pp")
    labels = [(bg, "Ferrite / correct in error maps"), (fg, "Martensite"), (ignore, "Ignored"),
              (miss, "Missed martensite"), (false, "False martensite")]
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in labels],
               loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5, .012))
    fig.savefig(path, dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--seed", type=int, help="Defaults to the first predeclared seed")
    parser.add_argument("--limit", type=int, help="First N validation fields in the manifest, for preview")
    a = parser.parse_args()
    root = Path(a.runs)
    cfg = C.load(root / "B0/baseline/config.yaml")
    seed = cfg["seeds"][0] if a.seed is None else a.seed
    if seed not in cfg["seeds"] or (a.limit is not None and a.limit <= 0):
        parser.error("Choose a trained seed and a positive limit")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if os.getenv("DP800_REQUIRE_CUDA") == "1" and device != "cuda":
        raise RuntimeError("DP800_REQUIRE_CUDA=1 but CUDA is unavailable")
    d = cfg["data"]
    ids = read_split(d)["val"][:a.limit]
    pairs = {key: (ip, mp) for key, ip, mp in find_pairs(Path(d["root"]), **(d.get("val_pool") or d["train_pool"]))}
    out = root / "architecture_panels" / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    predictors = []
    for arm, tag, arch, title in MODELS:
        folder = root / arm / tag
        current = C.load(folder / "config.yaml")
        if current != C.with_changes(cfg, {"model.arch": arch}):
            raise ValueError(f"{folder} is not a matched architecture comparison")
        summary = json.loads((folder / "summary.json").read_text())
        check_result(summary, request_identity(current, arm, tag))
        if summary["status"] != "ok":
            raise ValueError(f"{folder} failed")
        model = build_model(C.with_changes(current, {"model.encoder_weights": "none"}), 2)
        ck = torch.load(folder / f"weights_seed{seed}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state"])
        predictors.append((title, model.to(device).eval(), ck["stats"]))
        del ck
    for name in ids:
        sample = _load(name, *pairs[name], cfg)
        outputs = [(label, predict_sample(model, sample, cfg, stats, device, 2))
                   for label, model, stats in predictors]
        plot(out / (name + ".png"), name, seed, sample.original_image, sample.mask, outputs, d.get("synthetic", False))
    print(f"Wrote {len(ids)} matched validation panels to {out}")


if __name__ == "__main__":
    main()
