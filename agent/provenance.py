"""Parameter provenance: every changed value names where it came from.

The project's aim is to show how literature found through the Valency MCP drives each decision. A proposal
therefore states, for every changed key (and every sub-parameter of `synthetic` as `synthetic.<name>`), a
source: a Valency-verified card ID from this iteration (E1, S2, R3, ...), `dp800_stats` for a number measured
on our own training set, or `assumption`. Literature arms must ground at least one parameter in a card; the
share of parameters grounded in Valency is recorded per iteration and summarised by scripts/valency_trace.py.
"""
from __future__ import annotations

OWN = ("dp800_stats", "assumption")
SCHEMA = {"type": "object"}  # {"key": {"source": "S1", "detail": "..."}}, keys vary with the proposal
QUESTIONS_SCHEMA = {"type": "array", "items": {"type": "string"}, "maxItems": 2}


def keys(changes) -> list[str]:
    out = []
    for k, v in (changes or {}).items():
        if k == "synthetic" and isinstance(v, dict):
            out += [f"synthetic.{s}" for s in v]
        else:
            out.append(k)
    return out


def normalise(prov) -> dict:
    """{key: {"source": str, "detail": str}}; a bare string counts as the source."""
    out = {}
    for k, v in (prov or {}).items() if isinstance(prov, dict) else []:
        if isinstance(v, dict):
            out[k] = {"source": str(v.get("source", "")).strip(), "detail": str(v.get("detail", ""))[:400]}
        elif isinstance(v, str):
            out[k] = {"source": v.split(":")[0].strip(), "detail": v[:400]}
    return out


def _expand(p: dict, need: list[str]) -> dict:
    """A single entry for "synthetic" stands for each of its sub-parameters that has no entry of its own."""
    if "synthetic" in p:
        for k in need:
            if k.startswith("synthetic.") and k not in p:
                p[k] = dict(p["synthetic"])
    return p


def errors(changes, prov, card_ids: set[str], use_literature: bool) -> list[str]:
    need = keys(changes)
    if not need:
        return []
    p = _expand(normalise(prov), need)
    missing = [k for k in need if k not in p]
    if missing:
        return [f"give provenance for every changed parameter; missing: {missing}"]
    allowed = set(OWN) | (card_ids if use_literature else set())
    bad = {k: p[k]["source"] for k in need if p[k]["source"] not in allowed}
    if bad:
        return [f"provenance source must be one of {sorted(allowed)}; got {bad}"]
    if use_literature and not any(p[k]["source"] in card_ids for k in need):
        return ["ground at least one changed parameter in a Valency card (provenance source = card ID)"]
    return []


def share(changes, prov, card_ids: set[str]) -> dict:
    need = keys(changes)
    p = _expand(normalise(prov), need)
    by = {"valency": 0, "dp800_stats": 0, "assumption": 0}
    for k in need:
        src = p.get(k, {}).get("source", "assumption")
        by["valency" if src in card_ids else src if src in OWN else "assumption"] += 1
    return {**by, "parameters": len(need)}
