"""Portable encoder-weight inventory. This module has no worker dependencies."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

MICRONET_ENCODERS = ("resnet34", "resnet50")
MICRONET_KINDS = ("micronet", "image-micronet")
SUPPORTED_PAIRS = tuple((e, k) for e in MICRONET_ENCODERS for k in (*MICRONET_KINDS, "imagenet"))
SUPPORTED_KEYS = {f"{e}:{k}" for e, k in SUPPORTED_PAIRS}


def microscopynet_url(encoder: str, kind: str) -> str:
    """NASA filenames are also used by the fetcher. Never called to download by the model."""
    if encoder not in MICRONET_ENCODERS or kind not in MICRONET_KINDS:
        raise ValueError(f"Unsupported MicroNet encoder and weight type: {encoder}:{kind}")
    version = "1.1" if (encoder, kind) == ("resnet50", "micronet") else "1.0"
    name = {"micronet": "microscopynet", "image-micronet": "imagenet-microscopynet"}[kind]
    return ("https://nasa-public-data.s3.amazonaws.com/microscopy_segmentation_models/"
            f"{encoder}_pretrained_{name}_v{version}.pth.tar")


def weight_filename(encoder: str, kind: str) -> str:
    if (encoder, kind) not in SUPPORTED_PAIRS:
        raise ValueError(f"Unsupported encoder and weight type: {encoder}:{kind}")
    if kind == "imagenet":
        return f"{encoder}.pth"
    return microscopynet_url(encoder, kind).rsplit("/", 1)[1]


def weight_path(encoder: str, kind: str) -> Path:
    """The worker controls the directories. A request can never supply an arbitrary file path."""
    if kind == "imagenet":
        root = os.environ.get("DP800_IMAGENET_DIR", "data/external/imagenet")
    else:
        root = os.environ.get("DP800_MICRONET_DIR", "data/external/microscopynet")
    return Path(root) / weight_filename(encoder, kind)


def validate_inventory(inventory: dict) -> dict[str, str]:
    if not isinstance(inventory, dict):
        raise ValueError("weight_inventory must map 'encoder:kind' to a SHA-256 digest")
    result = {}
    for key, digest in inventory.items():
        if key not in SUPPORTED_KEYS:
            raise ValueError(f"Unsupported weight_inventory entry: {key}")
        if not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
            raise ValueError(f"Invalid SHA-256 for {key}")
        result[key] = digest.lower()
    return result


def load_inventory(path: str | Path) -> dict[str, str]:
    return validate_inventory(json.loads(Path(path).read_text(encoding="utf-8")))


def approved_digest(model: dict, inventory: dict) -> str | None:
    """Check the complete candidate, including inherited weights after encoder changes."""
    allowed = validate_inventory(inventory)
    kind = model.get("encoder_weights")
    if kind in (None, "none"):
        return None
    if model.get("arch") == "TinySmoke":
        raise ValueError("TinySmoke has no pretrained encoder")
    encoder = model["encoder"]
    key = f"{encoder}:{kind}"
    if key not in SUPPORTED_KEYS:
        raise ValueError(f"Unsupported encoder and weight type: {key}")
    if key not in allowed:
        raise ValueError(f"{key} is missing from weight_inventory. Run scripts.check_weights on the worker.")
    return allowed[key]


def verified_bytes(path: Path, expected: str) -> bytes:
    """Hash and deserialize the same bytes, even if the cached file is later replaced."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Check the worker cache and weight_inventory.")
    return data
