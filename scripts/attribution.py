"""Compare observed validation trajectories with and without Valency.

Show cited papers and resources, and whether the control evaluated the same complete configuration.
Control coverage alone cannot establish that retrieval caused a particular gain.

python -m scripts.attribution --runs runs3 --arm B2 --control B2-noLit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import report_heading
from seg import ledger


def history(runs: Path, arm: str) -> list[dict]:
    # The final handoff sends the ledger and selections to the HPC. History files stay on the controller.
    events = [r for r in ledger.read(runs) if r.get("arm") == arm and r["kind"] == "iteration"]
    if events:
        return events
    p = runs / arm / "history.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def describe(arm, control, lit, ctrl):
    tried = {}
    for event in ctrl:
        if event.get("status") == "ok" and event.get("fingerprint"):
            tried.setdefault(event["fingerprint"], event["iter"])
    lines = [report_heading(f"Valency attribution for {arm} versus {control}"), "",
             f"Recorded iterations in {arm} and {control} were {len(lit)} and {len(ctrl)} respectively.",
             "The control column matches complete configuration fingerprints from successful trials. "
             "Each gain is relative to that arm's previous selection. A citation alone does not establish causality.", ""]
    if not tried:
        lines += ["**Control comparison unavailable.** No successful control configuration has been recorded.", ""]
    if arm == "B3":
        lines += ["B3 also changes model allocation. This comparison combines both effects.", ""]
    if any(h.get("weight_policy") == "discovery" for h in lit):
        lines += ["Exploratory run with additional weight access. Treat this as a combined intervention.", ""]
    lines += ["| Iter | Change | Accepted | Δ val mIoU | Valency papers | Cited resources | Control evaluated it |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    shared = unique = 0.
    for h in lit:
        fp = h.get("fingerprint")
        known = bool(tried and fp and h.get("status") == "ok")
        match = tried.get(fp) if known else None
        comparison = f"yes, iteration {match}" if match is not None else ("no" if known else "unknown")
        papers = " · ".join(f"{e.get('title', '')[:80]} ({e.get('doi_or_url')})" for e in h.get("evidence", []))
        delta = h.get("delta")
        if h.get("accepted") and delta is not None and known:
            if match is None:
                unique += delta
            else:
                shared += delta
        cells = [h["iter"], f"`{json.dumps(h.get('changes', {}), sort_keys=True)}`", h.get("accepted"),
                 f"{delta:+.4f}" if delta is not None else "—", papers or "—", ", ".join(h.get("resources") or []) or "—",
                 comparison]
        lines.append("| " + " | ".join(str(x).replace("|", r"\|").replace("\n", " ") for x in cells) + " |")
    if tried and any(h.get("status") == "ok" and h.get("fingerprint") for h in lit):
        def gain(events):
            return sum(h.get("delta") or 0. for h in events if h.get("accepted"))
        lines += ["", f"Accepted gain on configurations also evaluated by the control was {shared:+.4f}.",
                  f"Accepted gain on configurations unique to the observed {arm} search was {unique:+.4f}.",
                  f"The difference in cumulative accepted mIoU gain ({arm} minus {control}) was {gain(lit)-gain(ctrl):+.4f}."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--arm", default="B2", choices=["B2", "B3"])
    ap.add_argument("--control", default="B2-noLit", choices=["B2-noLit", "B2", "B3"])
    a = ap.parse_args()
    if a.arm == a.control:
        ap.error("Choose different experiment arms")
    runs = Path(a.runs)
    lit, ctrl = history(runs, a.arm), history(runs, a.control)
    if not lit:
        ap.error(f"No completed iterations for {a.arm}")
    text = describe(a.arm, a.control, lit, ctrl)
    out = runs / f"attribution_{a.arm}.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
