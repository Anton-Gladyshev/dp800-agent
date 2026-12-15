"""Shared validation decisions for human trials, agents, reports and final selection."""
from __future__ import annotations

import math
from statistics import mean

# These are changes in raw proportions except for fraction MAE (percentage points).
TARGETS = {
    "miou": ("val_miou_mean", 1),
    "fraction_mae_pp": ("val_frac_mae_mean", -1),
    "small_island_recall": ("val_small_island_recall", 1),
    "boundary_error": ("val_boundary_error", -1),
}


def selection_rules(cfg):
    settings = cfg.get("selection", {})
    rules = {"accept_margin": settings.get("accept_margin", 0.003),
             "max_frac_mae_increase_pp": settings.get("max_frac_mae_increase_pp")}
    for key, value in rules.items():
        if key == "max_frac_mae_increase_pp" and value is None:
            continue  # older experiments used only mIoU
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a nonnegative finite number")
    return rules


def diagnostic_means(results):
    """Keep absent small islands as missing rather than treating recall as zero."""
    diagnostics = [r["diagnostics"] for r in results]
    def avg(key):
        values = [d.get(key) for d in diagnostics]
        return mean(values) if values and all(v is not None for v in values) else None
    return {"val_small_island_recall": avg("small_island_recall"),
            "val_boundary_error": avg("error_rate_boundary_band")}


def metrics(row):
    return {k: row.get(field) for k, (field, _) in TARGETS.items()}


def assess(candidate, previous, baseline, rules, target="miou"):
    """Compare with the current incumbent. Also cap cumulative MAE drift from B0."""
    if candidate.get("status") != "ok":
        return dict(accepted=False, decision_reason="execution failed", hypothesis_outcome="untested")
    before, after = metrics(previous), metrics(candidate)
    if not all(v is not None and math.isfinite(v) for row in (before, after)
               for v in (row["miou"], row["fraction_mae_pp"])):
        raise ValueError("Missing or non-finite validation mIoU or fraction MAE")
    delta = {k: after[k] - before[k] if after[k] is not None and before[k] is not None else None
             for k in TARGETS}
    effect = delta[target]
    if effect is None:
        outcome = "unmeasurable"
    elif abs(effect) < 1e-12:
        outcome = "unchanged"
    else:
        outcome = "improved" if effect * TARGETS[target][1] > 0 else "worsened"
    margin = rules["accept_margin"]
    tolerance = rules.get("max_frac_mae_increase_pp")
    reasons = []
    if delta["miou"] <= margin + 1e-12:
        reasons.append(f"mIoU gain did not exceed {margin:g}")
    if tolerance is not None:
        limit = min(baseline["val_frac_mae_mean"], before["fraction_mae_pp"]) + tolerance
        if after["fraction_mae_pp"] > limit + 1e-12:
            reasons.append(f"fraction MAE exceeded {limit:.3f} pp")
    return dict(accepted=not reasons, decision_reason=", ".join(reasons) or "passed validation criteria",
                hypothesis_outcome=outcome, before=before, after=after, metric_deltas=delta,
                delta=delta["miou"])
