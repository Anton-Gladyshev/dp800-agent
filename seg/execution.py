"""One trial protocol for in-process, file handoff and external schedulers."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from . import config as C, ledger
from .signature import data_signature


def write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, mode="w", delete=False) as tmp:
        json.dump(obj, tmp, indent=2, default=float)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, p)


def add_runner(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage", action="store_true", help="Write a request and stop until summary.json is returned")
    mode.add_argument("--runner", help="Local executable which submits one request and returns its summary")
    parser.add_argument("--resume", action="store_true", help="Reconcile an existing trial or continue a saved arm")


def validate_name(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"Bad arm or tag {value!r}")


def request_identity(cfg, arm, tag):
    validate_name(arm)
    validate_name(tag)
    return dict(arm=arm, tag=tag, fingerprint=C.fingerprint(cfg), data_signature=data_signature(cfg))


def require_dispatch(runs, args):
    """Once requests are staged or dispatched, never execute a worker on the controller by accident."""
    marker = Path(runs) / "external_worker"
    if args.stage or args.runner:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch(exist_ok=True)
    elif marker.exists():
        raise SystemExit("External worker required for this run. Repeat with --runner or --stage.")


def check_result(summary, identity):
    for k, v in identity.items():
        if summary.get(k) != v:
            raise ValueError(f"Trial identity mismatch in {k}. Check the config, split, label map and run directory.")
    if summary.get("status") not in ("ok", "failed"):
        raise ValueError("Invalid trial status")


def submit(cfg, arm, tag, runs, meta, args):
    """Controller owns the ledger. Only the worker reads images and writes weights."""
    from .decision import selection_rules
    from .weights import approved_digest
    require_open(runs)
    require_dispatch(runs, args)
    approved_digest(cfg["model"], cfg.get("weight_inventory", {}))
    meta = {**meta, **selection_rules(cfg)}
    identity = request_identity(cfg, arm, tag)
    out = Path(runs) / arm / tag
    req, result = out / "request.json", out / "summary.json"
    payload = {**identity, "config": cfg}
    if req.exists():
        if not args.resume:
            raise SystemExit(f"{req} already exists. Use --resume or a new tag.")
        if json.loads(req.read_text()) != json.loads(json.dumps(payload)):
            raise SystemExit(f"Cannot change the config for {req}.")
    else:
        if result.exists():
            raise SystemExit(f"Refusing to overwrite {result}")
        out.mkdir(exist_ok=True, parents=True)
        C.save(cfg, out / "config.yaml")
        write_json(req, payload)
    if not result.exists():
        if args.stage:
            print(f"Waiting for {result}. Submit {req} to the worker, then repeat with --resume.")
            return None
        if args.runner:
            subprocess.run([str(Path(args.runner).resolve()), str(req)], check=True)
        else:
            from scripts.worker import execute
            execute(req)
    if not result.is_file():
        raise SystemExit(f"No {result} yet. Check the scheduler and restart with --resume.")
    summary = json.loads(result.read_text())
    check_result(summary, identity)
    summary["meta"] = {**meta, "architecture": cfg["model"]["arch"]}
    existing = [r for r in ledger.read(runs) if r.get("kind") == "trial"
                and r.get("arm") == arm and r.get("tag") == tag]
    if not existing:
        ledger.append(runs, {"kind": "trial", **{k: v for k, v in summary.items() if k != "diagnostics"}})
    else:
        check_result(existing[0], identity)
    return summary


def require_open(runs):
    if (Path(runs) / "handed_off").exists() or any(
            r["kind"] in ("test_eval", "test_start") for r in ledger.read(runs)):
        raise SystemExit("These runs have entered final evaluation. Use a fresh directory for new experiments.")


def baseline(cfg, runs):
    p = Path(runs) / "B0" / "baseline"
    if not (p / "summary.json").is_file():
        raise SystemExit("Run or resume B0 with tag baseline first.")
    s = json.loads((p / "summary.json").read_text())
    check_result(s, request_identity(cfg, "B0", "baseline"))
    if s["status"] != "ok":
        raise SystemExit(f"B0 failed. Fix the cause and start a fresh run directory. {s.get('error')}")
    if not any(r.get("kind") == "trial" and r["arm"] == "B0" and r["tag"] == "baseline"
               for r in ledger.read(runs)):
        raise SystemExit("Finish recording B0 first. Repeat its trial command with --resume.")
    return s
