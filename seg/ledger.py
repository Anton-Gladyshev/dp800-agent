"""Append-only JSONL ledger shared by all arms: trials, LLM calls, researcher effort, test accesses."""
from __future__ import annotations

import json
import time
from pathlib import Path


def append(runs_dir: str, rec: dict) -> None:
    p = Path(runs_dir) / "ledger.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}
    with open(p, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def read(runs_dir: str) -> list[dict]:
    p = Path(runs_dir) / "ledger.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
