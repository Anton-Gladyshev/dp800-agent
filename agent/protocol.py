"""Freeze comparable agent settings and bind pretrained choices to exact worker files."""
from __future__ import annotations

import json
from pathlib import Path

from seg import config as C, ledger, weights
from seg.execution import write_json


def prepare(a, args, start):
    a.setdefault("weight_policy", "fixed")
    if args.fetch_runner:
        a["fetch_runner"] = args.fetch_runner
    if (args.runner or args.stage) and not a.get("fetch_runner"):
        a["fetch_resources"] = False
    if a["weight_policy"] not in ("fixed", "discovery"):
        raise ValueError("Choose fixed or discovery for weight_policy.")
    if a["weight_policy"] == "discovery" and not (
        a["literature"] and a.get("resources") and a.get("fetch_resources", True)
        and a.get("allow_pretrained_changes")
    ):
        raise ValueError("Discovery requires Valency and worker fetching. Use fixed for B2-noLit.")
    if not a["literature"] and a.get("resources"):
        raise ValueError("Resource discovery requires Valency.")
    shared = {key: a.get(key) for key in ("weight_policy", "allow_pretrained_changes", "iterations")}
    shared.update(baseline=start["fingerprint"], data_signature=start["data_signature"])
    # Multiple controllers can start at once. All arms in a run must have the same opportunity.
    path = Path(a["runs"]) / "agent_protocol.json"
    with ledger.locked(a["runs"]):
        if path.exists() and json.loads(path.read_text()) != shared:
            raise SystemExit("Agent comparison changed. Use the same budget, B0 and weight policy or a fresh run.")
        if not path.exists():
            write_json(path, shared)
    meta = {**shared, "execution": "external" if args.runner or args.stage else "local",
            "remote_fetch": bool(a.get("fetch_runner")),
            **{k: a.get(k) for k in ("backend", "models", "literature", "resources",
                                     "fetch_resources", "fetch_datasets", "literature_tools", "fulltext",
                                     "fulltext_max_papers")}}
    if a.get("allow_external_data"):  # absent in older runs, so their protocol stays unchanged
        if not (a["literature"] and a.get("resources") and a.get("fetch_datasets")):
            raise ValueError("allow_external_data needs Valency resources and fetch_datasets")
        meta["allow_external_data"] = True
    if a.get("allow_synthetic"):
        if not a["literature"]:
            raise ValueError("allow_synthetic is for literature arms: the generator must follow retrieved papers")
        meta["allow_synthetic"] = True
    if a.get("data_only"):  # line 2: the B0 training recipe stays fixed, only the training data changes
        if not (a.get("allow_synthetic") or a.get("allow_external_data")) or a.get("allow_pretrained_changes"):
            raise ValueError("data_only needs allow_synthetic or allow_external_data and fixed pretrained weights")
        meta["data_only"] = True
    if a.get("figure_extract"):  # line 2: read micrograph figures of the synthesis-route papers
        meta["figure_extract"] = a.get("figure_model") or True
    return meta


def weight_options(cfg, a, found):
    """Map eligible pairs to a required resource citation, if the pair is newly discovered."""
    inventory = weights.validate_inventory(cfg.get("weight_inventory", {}))
    options = {key: None for key in inventory}
    if a.get("weight_policy") == "discovery":
        for resource in found or []:
            if not resource.get("fetched"):
                continue
            for encoder in weights.MICRONET_ENCODERS:
                for kind in weights.MICRONET_KINDS:
                    filename = weights.weight_filename(encoder, kind)
                    digest = resource.get("weight_sha256", {}).get(filename)
                    key = f"{encoder}:{kind}"
                    if digest and key not in options:
                        approved = weights.validate_inventory({key: digest})
                        options[key] = {"id": resource["id"], "sha256": approved[key]}
    return options


def action_space(description, a, options):
    lines = [line for line in description.splitlines() if not line.startswith("- model.encoder_weights:")]
    if a.get("allow_pretrained_changes") and options:
        labels = [key + (f" (cite {item['id']})" if item else "") for key, item in sorted(options.items())]
        lines.append("- model.encoder_weights: none or the weight suffix from these encoder:weight pairs only: "
                     + ", ".join(labels))
    else:
        lines.append("The current model.encoder_weights is fixed.")
    return "\n".join(lines)


def resolve_extra(entries, ids, datasets):
    """Bind agent-named external datasets to worker folders. Only fetched open datasets with listed folders."""
    out = []
    for i, e in enumerate(entries):
        r = datasets.get(e["resource"])
        if r is None:
            raise ValueError(f"extra_data[{i}].resource {e['resource']} is not a fetched open dataset with an inventory")
        if e["resource"] not in ids:
            raise ValueError(f"extra_data uses {e['resource']}; cite it in evidence_ids")
        dirs = {row["dir"] for row in r.get("inventory", [])}
        for k in ("images", "masks"):
            if e[k] not in dirs:
                raise ValueError(f"extra_data[{i}].{k} {e[k]!r} is not an image folder of {e['resource']}")
        if e["images"] == e["masks"]:
            raise ValueError(f"extra_data[{i}] images and masks must be different folders")
        out.append({"resource": e["resource"], "root": r["path"], "images": e["images"], "masks": e["masks"],
                    "label_map": {str(k): v for k, v in e["label_map"].items()}, "fraction": float(e["fraction"]),
                    **({"scale": e["scale"]} if "scale" in e else {}), "url": r.get("url"), "license": r.get("license")})
    return out


def candidate(cfg, changes, ids, a, options, datasets=None):
    changes = dict(changes)
    extra = changes.pop("extra_data", None)
    synthetic = changes.pop("synthetic", "absent")
    trial = C.with_changes(cfg, changes)
    if synthetic != "absent":
        if not a.get("allow_synthetic"):
            raise ValueError("synthetic training data is not allowed in this run")
        if synthetic:
            trial["synthetic"] = synthetic
        else:
            trial.pop("synthetic", None)
    if extra is not None:
        if not a.get("allow_external_data"):
            raise ValueError("external training data is not allowed in this run")
        trial["extra_data"] = resolve_extra(extra, ids, datasets or {})
    total = sum(e["fraction"] for e in trial.get("extra_data") or []) + (trial.get("synthetic") or {}).get("fraction", 0)
    if total > 0.6:
        raise ValueError("external plus synthetic fractions must sum to at most 0.6")
    m = trial["model"]
    if "model.encoder_weights" in changes and not a.get("allow_pretrained_changes"):
        raise ValueError("pretrained weights are fixed in this run")
    if m["arch"] in ("AttentionUnet", "UnetPlusPlus") and m["encoder"] != "resnet34":
        raise ValueError("Use resnet34 with AttentionUnet and UnetPlusPlus in this experiment")
    key = f"{m['encoder']}:{m.get('encoder_weights')}"
    addition = options.get(key)
    if addition:
        if addition["id"] not in ids:
            raise ValueError(f"{key} needs a worker-verified resource citation {addition['id']}")
        trial.setdefault("weight_inventory", {})[key] = addition["sha256"]
    weights.approved_digest(m, trial.get("weight_inventory", {}))
    return trial
