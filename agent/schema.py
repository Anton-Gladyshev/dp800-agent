"""The action space: which config keys an agent may change, and to what. Data, budget and seeds are not in it."""
from __future__ import annotations

from typing import Any

SPACE: dict[str, dict] = {
    "model.arch": {"choices": ["Unet", "UnetPlusPlus", "AttentionUnet", "FPN", "DeepLabV3Plus", "MAnet", "UPerNet", "Segformer"],
                   "note": "AttentionUnet adds spatial gates on U-Net skips. Use resnet34 for it and UnetPlusPlus."},
    "model.encoder": {"choices": ["resnet34", "resnet50", "se_resnext50_32x4d", "efficientnet-b4", "mit_b2",
                                  "tu-convnext_tiny"]},
    "model.encoder_weights": {"choices": ["imagenet", "micronet", "image-micronet", "none"],
                              "note": "imagenet requires cached weights when training offline. micronet and "
                                      "image-micronet (MicroNet microscopy pretraining) need a fetched resource"},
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


def describe() -> str:
    lines = []
    for k, s in SPACE.items():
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


def validate(changes: dict[str, Any]) -> list[str]:
    if not isinstance(changes, dict):
        return ["changes must be a JSON object"]
    errs = []
    if not changes:
        errs.append("no changes proposed")
    if len(changes) > MAX_CHANGES:
        errs.append(f"at most {MAX_CHANGES} keys per iteration (got {len(changes)})")
    for k, v in changes.items():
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
