"""Config loading, dotted-path access and hashing."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml


def load(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def get(cfg: dict, dotted: str) -> Any:
    node = cfg
    for k in dotted.split("."):
        node = node[k]
    return node


def set_(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def with_changes(cfg: dict, changes: dict[str, Any]) -> dict:
    new = copy.deepcopy(cfg)
    for k, v in changes.items():
        set_(new, k, v)
    return new


def parse_override(s: str) -> tuple[str, Any]:
    """'optim.lr=1e-3' -> ('optim.lr', 0.001). Values are parsed as YAML."""
    key, _, raw = s.partition("=")
    value = yaml.safe_load(raw)
    if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+(?:[.][0-9]*)?[eE][+-]?[0-9]+", raw.strip()):
        value = float(raw)
    return key.strip(), value


def trainable_part(cfg: dict) -> dict:
    """The parts of a config that define a candidate (everything except data paths)."""
    return {k: v for k, v in cfg.items() if k not in ("data",)}


def fingerprint(cfg: dict) -> str:
    blob = json.dumps(trainable_part(cfg), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def diff(a: dict, b: dict, prefix: str = "") -> dict[str, tuple[Any, Any]]:
    """Dotted-path differences between two configs."""
    out: dict[str, tuple[Any, Any]] = {}
    for k in sorted(set(a) | set(b)):
        p = f"{prefix}{k}"
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict):
            out.update(diff(va, vb, p + "."))
        elif va != vb:
            out[p] = (va, vb)
    return out
