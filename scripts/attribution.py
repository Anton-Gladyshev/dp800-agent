"""Which gains came from Valency? Compare a literature arm with its no-literature control.

For every accepted change in the literature arm the table shows the cited Valency papers, any Valency-sourced
resource (R ID) it used, and whether the control arm reached the same setting without literature. A gain counts
as Valency-specific only when the control never tried that setting or a resource found through Valency was used.

python -m scripts.attribution --runs runs3 --arm B2 --control B2-noLit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def history(runs: Path, arm: str) -> list[dict]:
    p = runs / arm / "history.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--arm", default="B2")
    ap.add_argument("--control", default="B2-noLit")
    a = ap.parse_args()
    runs = Path(a.runs)
    lit, ctrl = history(runs, a.arm), history(runs, a.control)
    tried = {}
    for h in ctrl:
        for k, v in (h.get("changes") or {}).items():
            tried.setdefault((k, json.dumps(v)), h["iter"])
    lines = [f"# Valency attribution: {a.arm} vs {a.control}", "",
             "| Iter | Change | Accepted | Δ val mIoU | Valency papers | Valency resources | Control reached it |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    own = specific = 0.0
    for h in lit:
        ch = h.get("changes") or {}
        seen = [tried.get((k, json.dumps(v))) for k, v in ch.items()]
        same = all(s is not None for s in seen) and bool(ch)
        papers = "; ".join(f"{e.get('title', '')[:50]} ({e.get('doi_or_url')})" for e in h.get("evidence", []))
        res = ", ".join(h.get("resources") or [])
        d = h.get("delta")
        if h.get("accepted") and d:
            if res or not same:
                specific += d
            else:
                own += d
        lines.append(f"| {h['iter']} | `{json.dumps(ch)}` | {h.get('accepted')} | "
                     f"{d:+.4f} | {papers or '-'} | {res or '-'} | "
                     f"{'yes, iter ' + ','.join(str(s) for s in seen) if same else 'no'} |" if d is not None else
                     f"| {h['iter']} | `{json.dumps(ch)}` | {h.get('accepted')} | - | {papers or '-'} | {res or '-'} | - |")
    lines += ["", f"Accepted gain that the control also found without literature: {own:+.4f}",
              f"Accepted gain specific to Valency (new setting or Valency-sourced resource): {specific:+.4f}"]
    out = runs / f"attribution_{a.arm}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
