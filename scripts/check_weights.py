"""Inspect local encoder weights on the worker CPU. No downloads or training.

python -m scripts.check_weights --out data/weights.json --update-config configs/b0.yaml
python -m scripts.check_weights --check-config configs/b0.yaml

Place local ResNet34/50 ImageNet state dicts in data/external/imagenet/<encoder>.pth.
MicroNet uses NASA's original filenames under data/external/microscopynet.
The inventory pins the exact bytes you approved. Verify upstream provenance separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from seg import config
from seg.execution import write_json
from seg.weights import SUPPORTED_PAIRS, approved_digest, validate_inventory, verified_bytes, weight_path


def check_file(encoder: str, kind: str, expected: str | None = None) -> str:
    """Load only the encoder on CPU to check keys, shapes, tensors and optional hash."""
    path = weight_path(encoder, kind)
    data = path.read_bytes() if expected is None else verified_bytes(path, expected)
    from segmentation_models_pytorch.encoders import get_encoder
    from seg.model import load_encoder
    target = get_encoder(encoder, in_channels=3, weights=None)
    load_encoder(target, data)
    return expected or hashlib.sha256(data).hexdigest()


def check_selected(cfg: dict) -> str | None:
    model = cfg["model"]
    digest = approved_digest(model, cfg.get("weight_inventory", {}))
    if digest is not None:
        check_file(model["encoder"], model["encoder_weights"], digest)
    return digest


def scan() -> dict[str, str]:
    return {f"{encoder}:{kind}": check_file(encoder, kind)
            for encoder, kind in SUPPORTED_PAIRS if weight_path(encoder, kind).is_file()}


def check_config(path: Path) -> dict[str, str]:
    cfg = config.load(path)
    inventory = validate_inventory(cfg.get("weight_inventory", {}))
    approved_digest(cfg["model"], inventory)
    for key, digest in inventory.items():
        encoder, kind = key.split(":")
        check_file(encoder, kind, digest)
    return inventory


def update_config(path: Path, inventory: dict) -> None:
    """Replace only the inline inventory mapping and verify the resulting YAML before installing."""
    import yaml
    inventory = validate_inventory(inventory)
    if not inventory:
        raise ValueError("No compatible files found. Leaving the configuration unchanged.")
    original = path.read_bytes().decode("utf-8")
    field = re.compile(r"^(weight_inventory:[ \t]*)\{[^\r\n{}]*\}([ \t]*(?:#[^\r\n]*)?\r?)$", re.M)
    replacement = json.dumps(inventory, sort_keys=True)
    updated, count = field.subn(lambda m: m[1] + replacement + m[2], original)
    if count != 1:
        raise ValueError("Expected one top-level inline weight_inventory: {} in the config")
    cfg = yaml.safe_load(original)
    cfg["weight_inventory"] = inventory
    if yaml.safe_load(updated) != cfg:
        raise ValueError("Could not preserve configuration. No changes written.")
    approved_digest(cfg["model"], inventory)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(updated.encode("utf-8"))
    try:
        os.chmod(tmp.name, path.stat().st_mode & 0o777)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="write the verified inventory JSON")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--update-config", type=Path, help="pin all available compatible files before B0")
    mode.add_argument("--check-config", type=Path, help="verify every pinned file without changing the config")
    a = parser.parse_args()
    cfg_path = a.update_config or a.check_config
    if a.out and cfg_path and a.out.resolve() == cfg_path.resolve():
        parser.error("--out must be different from the configuration file")
    inventory = check_config(a.check_config) if a.check_config else scan()
    if a.update_config:
        update_config(a.update_config, inventory)
    if a.out:
        write_json(a.out, inventory)
    print(json.dumps(inventory, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
