"""The action space: which config keys an agent may change, and to what. Data, budget and seeds are not in it."""
from __future__ import annotations

from typing import Any

SPACE: dict[str, dict] = {
    "model.arch": {"choices": ["Unet", "UnetPlusPlus", "AttentionUnet", "FPN", "DeepLabV3Plus", "MAnet", "UPerNet", "Segformer"],
                   "note": "AttentionUnet adds spatial gates on U-Net skips. Use resnet34 for it and UnetPlusPlus."},
    "model.encoder": {"choices": ["resnet34", "resnet50", "se_resnext50_32x4d", "efficientnet-b4", "mit_b2",
                                  "tu-convnext_tiny"]},
    "model.encoder_weights": {"choices": ["imagenet", "micronet", "image-micronet", "none"],
                              "note": "Only explicitly inventoried pairs can use pretrained weights"},
    "input.scale": {"choices": [0.25, 0.375, 0.5, 0.75, 1.0]},
    "input.crop": {"choices": [256, 384, 512, 768]},
    "input.clahe": {"type": "bool"},
    "input.normalize": {"choices": ["per_image", "dataset"]},
    "aug.flip": {"type": "bool"},
    "aug.rot90": {"type": "bool"},
    "aug.brightness_contrast": {"range": [0.0, 0.4]},
    "aug.gamma": {"range": [0.0, 0.5]},
    "aug.noise": {"range": [0.0, 0.1]},
    "aug.blur": {"range": [0.0, 0.5]},
    "aug.scale_jitter": {"range": [0.0, 0.4]},
    "loss.name": {"choices": ["ce", "dice", "ce_dice", "focal", "lovasz", "ce_lovasz"]},
    "loss.dice_weight": {"range": [0.0, 1.0]},
    "loss.class_weights": {"type": "weights2", "note": "null or [w_ferrite, w_martensite], each 0.2-5"},
    "optim.name": {"choices": ["adamw", "sgd"]},
    "optim.lr": {"range": [1e-5, 3e-2]},
    "optim.weight_decay": {"range": [0.0, 0.1]},
    "optim.scheduler": {"choices": ["cosine", "poly", "constant"]},
    "infer.tta": {"choices": ["none", "flip", "flip_rot"]},
    "infer.overlap": {"range": [0.0, 0.5]},
    "infer.min_island_px": {"range": [0, 2000], "type": "int"},
}

MAX_CHANGES = 3
EXTRA_NOTE = ("list of up to 2 objects {resource: R-id of a fetched open dataset, images: dir, masks: dir "
              "(both from its inventory), label_map: {raw mask value: 0 ferrite | 1 martensite | 255 ignore}, "
              "fraction: share of training crops 0.05-0.5, optional scale}; [] removes external data. "
              "Training only: validation and test stay DP800")


SYNTH_NOTE = ("null, or an object {fraction: share of training crops 0.05-0.5, n_images 50-400, "
              "martensite_fraction: [lo, hi] in 0.02-0.7, grain_size_px 10-400 and island_size_px 2-100 (native "
              "pixels), placement: random|boundary|banded|mixed, texture: procedural|real_patches, noise 0-0.1, "
              "blur 0-3, style: none|cyclegan}: procedural ferrite/martensite micrographs with exact masks, "
              "training only. style cyclegan translates them to the look of our real SEM images (masks kept); "
              "it works only when the CycleGAN weights file exists on the worker")
SYNTH_STYLES = ("none", "cyclegan")
SYNTH_RANGES = {"fraction": (0.05, 0.5), "n_images": (50, 400), "grain_size_px": (10, 400),
                "island_size_px": (2, 100), "noise": (0.0, 0.1), "blur": (0.0, 3.0)}


def validate_synthetic(v) -> list[str]:
    if v is None:
        return []
    if not isinstance(v, dict) or "fraction" not in v:
        return ["synthetic must be null or an object with at least fraction"]
    errs = []
    for k, x in v.items():
        if k in SYNTH_RANGES:
            lo, hi = SYNTH_RANGES[k]
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not lo <= x <= hi:
                errs.append(f"synthetic.{k} must be in [{lo}, {hi}]")
            elif k == "n_images" and type(x) is not int:
                errs.append("synthetic.n_images must be an integer")
        elif k == "martensite_fraction":
            if not (isinstance(x, list) and len(x) == 2 and all(type(y) in (int, float) and 0.02 <= y <= 0.7 for y in x)
                    and x[0] <= x[1]):
                errs.append("synthetic.martensite_fraction must be [lo, hi] with 0.02 <= lo <= hi <= 0.7")
        elif k == "placement":
            if x not in ("random", "boundary", "banded", "mixed"):
                errs.append("synthetic.placement must be random, boundary, banded or mixed")
        elif k == "texture":
            if x not in ("procedural", "real_patches"):
                errs.append("synthetic.texture must be procedural or real_patches")
        elif k == "style":
            if x not in SYNTH_STYLES:
                errs.append("synthetic.style must be none or cyclegan")
        else:
            errs.append(f"synthetic.{k} is not a generator parameter")
    return errs


def validate_extra(v) -> list[str]:
    if not isinstance(v, list) or len(v) > 2:
        return ["extra_data must be a list of at most 2 entries"]
    errs, total = [], 0.0
    for i, e in enumerate(v):
        if not isinstance(e, dict) or set(e) - {"resource", "images", "masks", "label_map", "fraction", "scale"}:
            errs.append(f"extra_data[{i}] needs only resource, images, masks, label_map, fraction, scale")
            continue
        if not all(isinstance(e.get(k), str) and e[k] for k in ("resource", "images", "masks")):
            errs.append(f"extra_data[{i}] needs resource, images and masks strings")
        lm = e.get("label_map")
        if not isinstance(lm, dict) or not lm or not all(
                str(k).isdigit() and type(x) is int and x in (0, 1, 255) for k, x in lm.items()):
            errs.append(f"extra_data[{i}].label_map must map raw integer values to 0, 1 or 255")
        f = e.get("fraction")
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not 0.05 <= f <= 0.5:
            errs.append(f"extra_data[{i}].fraction must be in [0.05, 0.5]")
        else:
            total += f
        if "scale" in e and e["scale"] not in SPACE["input.scale"]["choices"]:
            errs.append(f"extra_data[{i}].scale must be one of {SPACE['input.scale']['choices']}")
    if total > 0.6:
        errs.append("extra_data fractions must sum to at most 0.6")
    return errs


DATA_KEYS = ("extra_data", "synthetic")


def describe(extra: bool = False, synthetic: bool = False, data_only: bool = False) -> str:
    lines = [f"- extra_data: {EXTRA_NOTE}"] if extra else []
    if synthetic:
        lines.append(f"- synthetic: {SYNTH_NOTE}")
    for k, s in ({} if data_only else SPACE).items():
        if "choices" in s:
            d = "one of " + ", ".join(map(str, s["choices"]))
        elif s.get("type") == "bool":
            d = "true/false"
        elif s.get("type") == "weights2":
            d = "null or [w_ferrite, w_martensite]"
        else:
            d = f"{'integer' if s.get('type') == 'int' else 'number'} in [{s['range'][0]}, {s['range'][1]}]"
        lines.append(f"- {k}: {d}" + (f" ({s['note']})" if s.get("note") else ""))
    return "\n".join(lines)


def validate(changes: dict[str, Any], extra: bool = False, synthetic: bool = False,
             data_only: bool = False) -> list[str]:
    if not isinstance(changes, dict):
        return ["changes must be a JSON object"]
    errs = []
    if not changes:
        errs.append("no changes proposed")
    if len(changes) > MAX_CHANGES:
        errs.append(f"at most {MAX_CHANGES} keys per iteration (got {len(changes)})")
    for k, v in changes.items():
        if data_only and k not in DATA_KEYS:
            errs.append(f"{k} is fixed: this run changes only the training data")
            continue
        if k == "extra_data" and extra:
            errs += validate_extra(v)
            continue
        if k == "synthetic" and synthetic:
            errs += validate_synthetic(v)
            continue
        s = SPACE.get(k)
        if s is None:
            errs.append(f"{k} is not an editable key")
            continue
        if "choices" in s and (isinstance(v, bool) or v not in s["choices"]):
            errs.append(f"{k}={v!r} not in {s['choices']}")
        elif s.get("type") == "bool" and not isinstance(v, bool):
            errs.append(f"{k} must be true/false")
        elif s.get("type") == "weights2":
            if v is not None and not (isinstance(v, list) and len(v) == 2 and all(
                    type(x) in (int, float) and 0.2 <= x <= 5 for x in v)):
                errs.append(f"{k} must be null or two numbers in [0.2, 5]")
        elif "range" in s:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (s["range"][0] <= v <= s["range"][1]):
                errs.append(f"{k}={v!r} outside {s['range']}")
            elif s.get("type") == "int" and type(v) is not int:
                errs.append(f"{k} must be an integer")
    return errs
