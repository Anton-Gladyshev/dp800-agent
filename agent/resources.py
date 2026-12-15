"""Resource step of the agent loop: Valency papers -> data and weight links -> open-license fetch on the worker.

Valency returns paper records only. The links to data and weights come from following those papers
(scripts/find_data.py). Every resource keeps the Valency identifier of the paper it came from.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from scripts import find_data

from . import prompts


def _load(path: Path) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def step(call, llm, a, it, queries, hypotheses, arm_dir: Path) -> list[dict]:
    """Search, follow and fetch. Returns all resources known to this arm, with stable R IDs."""
    store = arm_dir / "resources.json"
    known = _load(store)
    by_url = {r["url"]: r for r in known}
    data_queries = [f"{q} dataset" for q in queries[:2]] + find_data.QUERIES[:2]
    r = call(llm, a, it, "resources", find_data.search_prompt(data_queries, find_data.DATASET_PAPER),
             prompts.LIT_SCHEMA)
    papers = [{k: c.get(k) for k in ("title", "year", "doi_or_url", "source_id", "finding", "tool")}
              for c in r.verified_cards]
    seen_papers = {r.get("valency_paper") for r in known}
    new = [p for p in papers if (p.get("source_id") or p.get("doi_or_url")) not in seen_papers]
    rows = find_data.follow(new) if new else []
    for p in rows:
        for s in p["sources"]:
            if s["url"] in by_url:
                continue
            res = dict(id=f"R{len(by_url) + 1}", iter=it, title=p.get("title"),
                       valency_paper=p.get("source_id") or p.get("doi_or_url"), valency_tool=p.get("tool"),
                       open=bool(s.get("license") and find_data.OPEN.match(str(s["license"]))),
                       fetched=False, path=None, **s)
            by_url[s["url"]] = res
    resources = list(by_url.values())
    todo = [x for x in resources if x["open"] and not x["fetched"] and x["kind"] in ("github", "zenodo", "figshare")]
    if todo:
        req = arm_dir / f"fetch_it{it:02d}.json"
        req.write_text(json.dumps([{"title": x["title"], "source_id": x["valency_paper"], "sources": [
            {k: v for k, v in x.items() if k not in ("id", "iter", "title", "valency_paper", "valency_tool",
                                                     "open", "fetched", "path")}]} for x in todo], indent=1))
        log = fetch(a, req)
        for x in todo:
            st = next((e["status"] for e in log if e["url"] == x["url"]), "not attempted")
            x["fetch_status"] = st
            x["fetched"] = st in ("downloaded", "already present")
            if x["fetched"]:
                x["path"] = str(Path(a.get("resource_dir", "data/external")) /
                                find_data.local_name(x["url"])).replace("\\", "/")
    store.write_text(json.dumps(resources, indent=1))
    return resources


def fetch(a, request: Path) -> list[dict]:
    """Download on the machine that trains. A fetch runner reaches a remote worker's login node."""
    runner = a.get("fetch_runner")
    if not runner:
        return find_data.download(json.loads(request.read_text()), Path(a.get("resource_dir", "data/external")),
                                  int(a.get("resource_max_gb", 5) * 1e9))
    out = subprocess.run([str(Path(runner).resolve()), str(request)], capture_output=True, text=True, timeout=7200)
    if out.returncode:
        raise SystemExit(f"Fetch runner failed: {out.stderr[-500:]}")
    lines = [l for l in out.stdout.splitlines() if l.startswith("[")]
    return json.loads(lines[-1]) if lines else []
