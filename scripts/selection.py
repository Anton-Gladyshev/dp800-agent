"""One definition of the chosen model for validation, test and reporting."""
from __future__ import annotations

import json
from pathlib import Path

from seg import ledger

BASELINE = ("B0", "baseline")


def trial(records, source):
    """Return a unique successful record. Reused trial tags are ambiguous."""
    matches = [r for r in records if r.get("kind") == "trial"
               and (r["arm"], r["tag"]) == source and r["status"] == "ok"]
    if len(matches) != 1:
        raise ValueError(f"Expected one successful trial for {'/'.join(source)}, got {len(matches)}")
    return matches[0]


def improved(score, previous, baseline):
    return score - previous > baseline.get("meta", {}).get("accept_margin", 0.003)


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
            if improved(candidate["val_miou_mean"], winner["val_miou_mean"], base):
                winner = candidate
        return winner["arm"], winner["tag"]
    tag = json.loads((Path(runs) / arm / "state.json").read_text())["best_tag"]
    return BASELINE if tag == "it00" else (arm, tag)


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
