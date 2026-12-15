"""Run B0 or a researcher-led B1 candidate, optionally as a staged HPC job."""
import argparse
import json
from pathlib import Path

from seg import config as C
from seg.execution import add_runner, baseline, submit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--arm", required=True, choices=["B0", "B1"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--set", action="append", default=[], help="dotted.key=value override (YAML)")
    ap.add_argument("--note", default="", help="B1 reasoning and reference")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--save-weights", action="store_true", help="Retained for compatibility. Weights always saved.")
    add_runner(ap)
    a = ap.parse_args()
    if a.arm == "B0" and a.tag != "baseline":
        ap.error("Use --tag baseline. Use a separate --runs directory for pilots.")
    changes = dict(C.parse_override(s) for s in a.set)
    cfg = C.with_changes(C.load(a.config), changes)
    if a.arm == "B1":
        b0 = C.load(Path(a.runs) / "B0/baseline/config.yaml")
        baseline(b0, a.runs)
        for k in ("data", "seeds", "budget", "selection", "weight_inventory"):
            if cfg.get(k) != b0.get(k):
                ap.error(f"{k} must match B0")
        changes = {k: v[1] for k, v in C.diff(b0, cfg).items()}
    s = submit(cfg, a.arm, a.tag, a.runs, {"changes": changes, "note": a.note,
               "accept_margin": cfg.get("selection", {}).get("accept_margin", 0.003)}, a)
    if s:
        print(json.dumps({k: s.get(k) for k in ("status", "val_miou_mean", "val_miou_std", "val_frac_mae_mean",
                                              "val_iou_per_class", "wall_seconds", "error")}, indent=1))
        if s["status"] != "ok":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
