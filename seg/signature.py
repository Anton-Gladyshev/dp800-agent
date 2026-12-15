"""Portable split and label identity for both the controller and the training worker."""

import hashlib
import json
from pathlib import Path

DEFAULT_SIZES = {"train": 143, "val": 20, "test": 7}


def validate_split(split: dict, sizes: dict = DEFAULT_SIZES) -> None:
    """Validate identities and optional original-field grouping without reading test pixels."""
    groups = split.get("groups")
    if groups is not None and not isinstance(groups, dict):
        raise ValueError("groups must map sample IDs to original field IDs")
    seen, owners = set(), {}
    for part in DEFAULT_SIZES:
        ids = split.get(part)
        expected = sizes[part]
        if not isinstance(ids, list) or len(ids) != expected or expected <= 0:
            raise ValueError(f"expected exactly {expected} {part} pairs")
        for key in ids:
            if not isinstance(key, str) or not key or Path(key).name != key or key in (".", ".."):
                raise ValueError(f"invalid sample ID {key!r}")
            if key in seen:
                raise ValueError(f"duplicate or overlapping sample ID {key}")
            seen.add(key)
            if groups is not None:
                field = groups.get(key)
                if type(field) not in (int, str) or not str(field).strip():
                    raise ValueError(f"missing field ID for {key}")
                if owners.setdefault(str(field), part) != part:
                    raise ValueError(f"original field {field} spans multiple partitions")


def read_split(d: dict) -> dict:
    split = json.loads(Path(d["split_file"]).read_text())
    validate_split(split, d.get("split_sizes", DEFAULT_SIZES))
    if d["classes"] != ["ferrite", "martensite"]:
        raise ValueError("classes must be [ferrite, martensite], in that order")
    return split


def data_signature(cfg: dict) -> str:
    """Stable across machines; identifies partition contents and label semantics, not raw pixels."""
    d = cfg["data"]
    identity = {"split": read_split(d), "classes": d["classes"],
                "labels": {str(k): v for k, v in d["label_map"].items()}}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
