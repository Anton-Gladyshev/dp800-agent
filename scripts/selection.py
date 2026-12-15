"""One definition of the chosen model for validation, test and reporting."""
from __future__ import annotations

import json
from pathlib import Path

from seg import ledger
from seg.decision import assess, selection_rules

BASELINE = ("B0", "baseline")


def trial(records, source):
    """Return a unique successful record. Reused trial tags are ambiguous."""
    matches = [r for r in records if r.get("kind") == "trial"
               and (r["arm"], r["tag"]) == source and r["status"] == "ok"]
    if len(matches) != 1:
        raise ValueError(f"Expected one successful trial for {'/'.join(source)}, got {len(matches)}")
    return matches[0]


def human_decision(candidate, previous, baseline):
    return assess(candidate, previous, baseline, selection_rules({"selection": baseline.get("meta", {})}))


def selected(runs, arm) -> tuple[str, str]:
    """Resolve the actual checkpoint owner, including a no-improvement fallback."""
    if arm == "B0":
        return BASELINE
    if arm == "B1":
        rows = ledger.read(runs)
        base = trial(rows, BASELINE)
        human = [r for r in rows if r.get("kind") == "trial" and r["arm"] == arm and r["status"] == "ok"]
        winner = base
        for candidate in human:
            if human_decision(candidate, winner, base)["accepted"]:
                winner = candidate
        return winner["arm"], winner["tag"]
    tag = json.loads((Path(runs) / arm / "state.json").read_text())["best_tag"]
    return BASELINE if tag == "it00" else (arm, tag)


def require_complete(runs, records, arms):
    """Check all requested selections before any access to test labels."""
    for arm in set(arms) - {"B0"}:
        if arm not in {"B1", "B2", "B3", "B2-noLit"}:
            raise ValueError(f"Unknown experiment arm {arm}")
        folder = Path(runs) / arm
        if (folder / "pending.json").exists():
            raise ValueError(f"{arm} still has a pending proposal")
        rows = [r for r in records if r.get("arm") == arm]
        if arm == "B1":
            if not any(r["kind"] == "trial" for r in rows):
                raise ValueError("No B1 trial was attempted")
            continue
        events = [r for r in rows if r["kind"] == "iteration"]
        if not events:
            raise ValueError(f"{arm} has no completed iterations")
        state = json.loads((folder / "state.json").read_text())
        expected = state.get("protocol", {}).get("iterations", len(events))
        stopped = state.get("stop_reason") in ("budget_exhausted", "operator_stop") and len(events) < expected
        if (state["iterations"] != len(events) or (len(events) != expected and not stopped) or
                [e["iter"] for e in events] != list(range(1, len(events) + 1))):
            raise ValueError(f"Incomplete or inconsistent history for {arm}")
        winner = next((e["tag"] for e in reversed(events) if e["accepted"]), "it00")
        if winner != state["best_tag"]:
            raise ValueError(f"{arm} selection differs from the ledger")


def latest_test(records, arm, source):
    """Do not pair a stale result with a different tag or an interrupted re-test."""
    events = [r for r in records if r.get("arm") == arm and r.get("kind") in ("test_start", "test_eval")]
    if not events:
        return None
    last = events[-1]
    if last["kind"] != "test_eval":
        raise RuntimeError(f"{arm} has an incomplete test attempt. Inspect the ledger before overriding.")
    chosen = trial(records, source)
    if ((last["source_arm"], last["tag"]) != source or last["fingerprint"] != chosen["fingerprint"]
            or last["data_signature"] != chosen["data_signature"]):
        raise ValueError(f"{arm} test record does not match the selected trial. Keep test results separate.")
    return last
