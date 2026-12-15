"""Log researcher effort for B1 (or any manual work) into the shared ledger.

python -m scripts.log_effort --arm B1 --minutes 25 --what "read 2 papers on boundary losses, chose ce_dice"
"""
import argparse
import math

from seg import ledger
from seg.execution import require_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--minutes", type=float, required=True)
    ap.add_argument("--what", required=True)
    ap.add_argument("--phase", choices=["setup", "research"], default="research",
                    help="Separate initial configuration from recurring research effort")
    ap.add_argument("--who", default="")
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    require_open(a.runs)
    if not math.isfinite(a.minutes) or a.minutes < 0:
        ap.error("Minutes must be finite and nonnegative")
    ledger.append(a.runs, {"kind": "effort", "arm": a.arm, "phase": a.phase, "minutes": a.minutes,
                           "what": a.what, "who": a.who})
    print("logged")


if __name__ == "__main__":
    main()
