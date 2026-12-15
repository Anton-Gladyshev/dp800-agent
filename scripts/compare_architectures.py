"""Run predeclared B1 trials from a common U-Net B0. Only model.arch varies."""
from __future__ import annotations

import argparse
from pathlib import Path

from seg import config as C
from seg.execution import add_runner, baseline, submit

VARIANTS = [
    ("unetpp", "UnetPlusPlus", "Test whether nested skip pathways improve boundaries. Zhou et al. https://arxiv.org/abs/1807.10165"),
    ("attention_unet", "AttentionUnet", "Test whether spatial gates reduce false positives without losing small islands. Oktay et al. https://arxiv.org/abs/1804.03999"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/b0.yaml")
    parser.add_argument("--runs", default="runs")
    add_runner(parser)
    a = parser.parse_args()
    cfg = C.load(a.config)
    if cfg["model"]["arch"] != "Unet" or cfg["model"]["encoder"] != "resnet34":
        parser.error("Use a common Unet / resnet34 baseline for this comparison.")
    if cfg["input"]["crop"] % 32 or cfg["infer"]["tile"] % 32:
        parser.error("Use crop and inference tile sizes divisible by 32.")
    b0 = Path(a.runs) / "B0/baseline"
    if not (b0 / "summary.json").exists() or a.resume:
        result = submit(cfg, "B0", "baseline", a.runs, {"changes": {},
                        "accept_margin": cfg["selection"]["accept_margin"],
                        "note": "Reference U-Net https://arxiv.org/abs/1505.04597"}, a)
        if result is None:
            return
    base = baseline(cfg, a.runs)
    if C.load(b0 / "config.yaml") != cfg:
        parser.error("The provided baseline config differs from the original B0.")
    failures, waiting = [], False
    for tag, arch, note in VARIANTS:
        edits = {"model.arch": arch}
        target = C.with_changes(cfg, edits)
        result = submit(target, "B1", tag, a.runs, {"changes": edits, "note": note}, a)
        if result is None:
            waiting = True
        elif result["status"] == "ok":
            print(f"{arch} validation mIoU {result['val_miou_mean']:.4f}, "
                  f"change from U-Net {result['val_miou_mean'] - base['val_miou_mean']:+.4f}")
        else:
            failures.append(f"{arch}: {result.get('error')}")
    if failures:
        raise SystemExit("\n".join(failures))
    if not waiting:
        print("Comparison complete. Generate the validation report with python -m scripts.report --runs", a.runs)


if __name__ == "__main__":
    main()
