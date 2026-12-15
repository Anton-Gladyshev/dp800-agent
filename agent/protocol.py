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
    return {**shared, "execution": "external" if args.runner or args.stage else "local",
            "remote_fetch": bool(a.get("fetch_runner")),
            **{k: a.get(k) for k in ("backend", "models", "literature", "resources",
                                     "fetch_resources", "fetch_datasets", "literature_tools", "fulltext",
                                     "fulltext_max_papers")}}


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


def candidate(cfg, changes, ids, a, options):
    trial = C.with_changes(cfg, changes)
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
