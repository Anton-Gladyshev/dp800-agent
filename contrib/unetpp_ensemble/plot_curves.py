"""Training-loss and validation-mIoU curves for B0 and every agent experiment.

  python plot_curves.py [agent_runs/b2_opus] [out.png]
Runs still training are drawn up to their latest epoch.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
agent_dir = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "agent_runs/b2_opus")
out = ROOT / (sys.argv[2] if len(sys.argv) > 2 else agent_dir / "curves.png")

# reference categorical palette, fixed order (slot 1 = B0); colour follows the run, not its rank
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

runs = [("B0 (150 ep)", ROOT / "runs/B0")]
for d in sorted((agent_dir / "exps").glob("E*")):
    if (d / "train_log.csv").exists():
        runs.append((d.name, d))
if len(runs) > len(SERIES):  # never generate a 9th hue: keep B0 + the 7 latest experiments
    runs = runs[:1] + runs[-(len(SERIES) - 1):]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
fig, (ax_l, ax_m) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

best_lines = []
for i, (name, d) in enumerate(runs):
    df = pd.read_csv(d / "train_log.csv")
    c = SERIES[i]
    done = (d / "results.json").exists()
    label = name if done else f"{name} (running)"
    ax_l.plot(df.epoch, df.loss, color=c, lw=2, label=label)
    if "val_miou" in df:
        v = df.dropna(subset=["val_miou"])
        ax_m.plot(v.epoch, v.val_miou, color=c, lw=2, marker="o", ms=4,
                  markeredgecolor="white", markeredgewidth=1, label=label)
        if len(v):
            j = v.val_miou.idxmax()
            best_lines.append((name, v.val_miou.max(), int(v.epoch[j]), c))
            ax_m.plot(v.epoch[j], v.val_miou[j], marker="o", ms=8, color=c,
                      markeredgecolor="white", markeredgewidth=1.5, zorder=5)

ax_l.set(title="Training loss per epoch", xlabel="Epoch", ylabel="Loss")
ax_m.set(title="Validation mIoU (20 images, no TTA)", xlabel="Epoch", ylabel="mIoU")
ax_m.set_ylim(0.82, 0.885)
for ax in (ax_l, ax_m):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.title.set_color(TEXT); ax.title.set_fontsize(11)

# direct note for the best checkpoint of each run, in text ink (not series colour)
txt = "\n".join(f"{n}: best {m:.4f} @ ep {e}" for n, m, e, _ in best_lines)
ax_m.text(0.98, 0.03, txt, transform=ax_m.transAxes, ha="right", va="bottom", fontsize=8, color=TEXT2,
          bbox=dict(facecolor="white", edgecolor=GRID, boxstyle="round,pad=0.4"))
ax_l.legend(frameon=False, fontsize=8, loc="upper right")
fig.text(0.01, 0.01, "Loss values are only comparable between runs with the same loss terms "
         "(e.g. a Lovasz term changes the scale). Large dot = checkpoint kept (best val mIoU). "
         "Final reported metrics use 8-fold TTA.", fontsize=8, color=TEXT2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(out)
print(out)
