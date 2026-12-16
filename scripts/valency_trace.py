"""Valency usage report: how literature found through the Valency MCP drove each decision of a run.

Reads only the run ledger (and the arm's synthesis-route cards) and writes a Markdown report:
- Valency calls per step (literature, resources, synthesis route), tool calls, papers verified, cost;
- every iteration: what changed, which Valency cards it cites (title, DOI), the source of each parameter
  (Valency card, dp800_stats or assumption), open questions sent back to Valency, and the result.

Usage: python -m scripts.valency_trace --runs runs_synth_l1 [--arm B2] [--out report.md]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import report_heading
from seg import ledger

VALENCY_STEPS = ("literature", "resources", "synth_route")


def _cards(runs: Path, arm: str) -> dict:
    """Card id per iteration -> card, from evidence.jsonl (line 1) and synth_route.jsonl (line 2)."""
    out = {}
    ev = runs / arm / "evidence.jsonl"
    if ev.exists():
        for line in ev.read_text().splitlines():
            c = json.loads(line)
            out[(c.get("iter"), c.get("id"))] = c
    sr = runs / arm / "synth_route.jsonl"
    if sr.exists():
        for line in sr.read_text().splitlines():
            r = json.loads(line)
            for c in r.get("cards", []):
                out[("route", r["iter"], c["id"])] = c
    return out


def _route_card(cards: dict, it: int, cid: str):
    """S cards are refreshed every few iterations: use the latest refresh at or before this iteration."""
    best = None
    for key, c in cards.items():
        if key[0] == "route" and key[2] == cid and key[1] <= it and (best is None or key[1] > best[0]):
            best = (key[1], c)
    return best[1] if best else None


def report(runs: Path, arm: str) -> str:
    rows = [r for r in ledger.read(runs) if r.get("arm") == arm]
    calls = [r for r in rows if r.get("kind") == "llm" and r.get("step") in VALENCY_STEPS]
    tool_calls = sum(len(r.get("retrievals") or []) for r in calls)
    by_step = Counter(r["step"] for r in calls)
    cards = _cards(runs, arm)
    papers = {c.get("doi_or_url") or c.get("title") for c in cards.values()}
    its = [r for r in rows if r.get("kind") == "iteration"]
    decided = [r for r in its if r.get("status") not in ("invalid_proposal",)]
    citing = [r for r in decided if r.get("evidence_ids")]
    share = Counter()
    for r in decided:
        for k, v in (r.get("valency_share") or {}).items():
            share[k] += v
    lines = [report_heading(f"Valency usage for {runs.name}/{arm}"), "",
             f"- Valency MCP calls: {len(calls)} ({', '.join(f'{k} {v}' for k, v in sorted(by_step.items()))}), "
             f"{tool_calls} verified tool calls, cost ${sum(r.get('cost_usd', 0) for r in calls):.2f}",
             f"- Papers verified from Valency responses: {len(papers)}",
             f"- Trained decisions citing Valency cards: {len(citing)} of {len(decided)}"]
    if share.get("parameters"):
        lines.append(f"- Parameter sources (iterations with provenance): Valency {share['valency']}, "
                     f"dp800_stats {share['dp800_stats']}, assumption {share['assumption']} "
                     f"of {share['parameters']}")
    lines += ["", "| it | change | driven by (Valency) | parameter sources | result |", "|---|---|---|---|---|"]
    for r in its:
        it = r["iter"]
        cited = []
        for cid in r.get("evidence_ids") or []:
            c = cards.get((it, cid)) or _route_card(cards, it, cid) or next(
                ({"title": "resource " + (x.get("url") or ""), "doi_or_url": x.get("valency_paper") or ""}
                 for x in r.get("cited_resources") or [] if x.get("id") == cid), {})
            cited.append(f"{cid}: {c.get('title', '?')[:70]} ({c.get('doi_or_url', '')})")
        prov = r.get("provenance") or {}
        src = "; ".join(f"{k}={v.get('source')}" for k, v in prov.items()) or "-"
        if r.get("status") == "invalid_proposal":
            res = "invalid proposal"
        elif r.get("val_miou_mean") is not None:
            d = r.get("delta")
            res = f"mIoU {r['val_miou_mean']:.4f}" + (f" ({d:+.4f})" if isinstance(d, (int, float)) else "") \
                + (" accepted" if r.get("accepted") else "")
        else:
            res = r.get("status", "")
        change = json.dumps(r.get("changes"), ensure_ascii=False)[:160].replace("|", "/")
        lines.append(f"| {it} | `{change}` | {'<br>'.join(cited) or '-'} | {src} | {res} |")
        if r.get("open_questions"):
            lines.append(f"|  | open questions sent to Valency: {' / '.join(r['open_questions'])} |  |  |  |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--arm", default="B2")
    ap.add_argument("--out")
    a = ap.parse_args()
    text = report(Path(a.runs), a.arm)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
