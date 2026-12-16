"""Resolve Valency papers to attributed resources and optionally fetch on the training host."""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

from scripts import find_data

from . import prompts


def _merge(known: list[dict], rows: list[dict]) -> list[dict]:
    by_url = {r["url"]: r for r in known}
    next_id = max([int(r["id"][1:]) for r in known] + [0]) + 1
    for p in rows:
        for s in p["sources"]:
            old = by_url.get(s["url"])
            origins = list((old or {}).get("origins", []))
            origins.extend(o for o in s.get("origins", []) if o not in origins)
            # Distinct titles for a paper and its linked dataset. Refresh
            # metadata but never renumber known resources.
            entry = dict(s)
            entry.update(id=old["id"] if old else f"R{next_id}",
                         iter=old["iter"] if old else p["iter"], origins=origins,
                         title=p.get("title"), resource_title=s.get("title"),
                         valency_paper=p.get("source_id") or p.get("doi_or_url"),
                         valency_tool=p.get("tool"), valency_result_sha256=p.get("result_sha256"))
            by_url[s["url"]] = entry
            if not old:
                next_id += 1
    return list(by_url.values())


def _request(resource: dict) -> dict:
    keys = ("url", "kind", "license", "size_bytes", "fetch", "files", "weights", "origins", "article_licenses")
    source = {k: resource[k] for k in keys if k in resource}
    source["title"] = resource.get("resource_title")
    return dict(title=resource["title"], source_id=resource["valency_paper"], sources=[source])


def _record_result(resource: dict, result: dict):
    status = resource["fetch_status"] = result.get("status", "not attempted")
    if status not in ("downloaded", "already present"):
        return
    artifacts = result.get("artifacts") or []
    if not artifacts or any(not re.fullmatch("[a-f0-9]{64}", item.get("sha256") or "")
                            or not item.get("size_bytes") or not item.get("path") for item in artifacts):
        resource["fetch_status"] = "missing artifact hashes"
        return
    by_name = {item["key"]: item for item in artifacts}
    weights, hashes = [], {}
    for w in resource.get("weights", []):
        item = by_name.get(w["key"], {})
        digest = result.get("weight_sha256", {}).get(w["key"])
        if not digest or digest != item.get("sha256") or w["url"] != item.get("url"):
            resource["fetch_status"] = "unverified weight artifact"
            return
        hashes[w["key"]] = digest
        weights.append({**w, **item})
    resource.update(fetched=True, path=result["dest"], artifacts=artifacts, weight_sha256=hashes,
                    inventory=result.get("inventory") or [])
    if weights:
        resource["weights"] = weights


def step(call, llm, a, it, queries, hypotheses, arm_dir: Path) -> list[dict]:
    """Record discovery even without downloads. Recheck cache integrity before claiming local availability."""
    store = arm_dir / "resources.json"
    known = json.loads(store.read_text()) if store.exists() else []
    data_queries = [f"{q} dataset" for q in queries[:2]] + find_data.QUERIES[:2]
    r = call(llm, a, it, "resources", find_data.search_prompt(data_queries, find_data.DATASET_PAPER),
             prompts.LIT_SCHEMA)
    rows = find_data.follow([find_data.paper_record(c) for c in r.verified_cards])
    resources = _merge(known, [dict(p, iter=it) for p in rows])
    todo = []
    for x in resources:
        x.update(open=bool(find_data.OPEN.match(str(x.get("license")))), fetched=False, path=None,
                 artifacts=[], weight_sha256={}, fetch_status="metadata only")
        for weight in x.get("weights", []):
            for key in ("sha256", "size_bytes", "path", "checksum"):
                weight.pop(key, None)
            # A resource refresh must never replace a checkpoint frozen for an ongoing comparison.
            digest = a.get("pinned_weights", {}).get(f"{weight.get('encoder')}:{weight.get('kind')}")
            if digest:
                weight["checksum"] = "sha256:" + digest
        if (a.get("fetch_resources", True) and x.get("origins") and x["open"]
                and x["kind"] in ("github", "zenodo", "figshare")
                and (x.get("weights") or a.get("fetch_datasets", False))):
            todo.append(x)
    find_data.atomic_json(store, resources)
    if todo:
        req = arm_dir / f"fetch_it{it:02d}.json"
        find_data.atomic_json(req, [_request(x) for x in todo])
        log = fetch(a, req)
        find_data.atomic_json(arm_dir / f"fetch_log_it{it:02d}.json", log)
        for x in todo:
            result = next((e for e in log if e.get("url") == x["url"]), {})
            _record_result(x, result)
        find_data.atomic_json(store, resources)
    return resources


def fetch(a, request: Path) -> list[dict]:
    """Send the identical transfer budget and cache path to the local or remote worker."""
    runner = a.get("fetch_runner")
    cap = float(a.get("resource_max_gb", 5))
    if not math.isfinite(cap) or cap <= 0:
        raise SystemExit("resource_max_gb must be positive and finite")
    dest = Path(a.get("resource_dir", "data/external"))
    if not runner:
        return find_data.download(json.loads(request.read_text()), dest, int(cap * 1e9))
    cmd = [str(Path(runner).resolve()), str(request), "--max-gb", str(cap), "--resource-dir", dest.as_posix()]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, check=True)
        log = json.loads(next(line for line in reversed(out.stdout.splitlines()) if line.startswith("[")))
        if not isinstance(log, list) or not all(isinstance(row, dict) for row in log):
            raise ValueError
        return log
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Resource fetch failed ({type(exc).__name__}). No downloads confirmed.") from exc
