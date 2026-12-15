"""Per-image test mIoU and martensite-fraction error: paper methods vs ours (from compare_paper.py output)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
df = pd.read_csv(ROOT / "runs/paper_comparison_per_image.csv")
methods = list(dict.fromkeys(df.method))
imgs = sorted(dict.fromkeys(df.img), key=lambda x: int(x[2:]))
labels = [f"{s[2:]}" for s in imgs]
# fixed categorical order (reference palette); DBGAN drawn hollow because it was trained on these images
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.0), dpi=150)
n = len(methods); w = 0.8 / n
for i, m in enumerate(methods):
    d = df[df.method == m].set_index("img").loc[imgs]
    x = [j + (i - (n - 1) / 2) * w for j in range(len(imgs))]
    leaked = "DBGAN" in m
    kw = dict(color=SERIES[i], s=46, zorder=3, edgecolors="white", linewidths=1)
    if leaked:
        kw.update(facecolors="white", edgecolors=SERIES[i], linewidths=1.8)
    lab = m + (" (trained on these images)" if leaked else "")
    a1.scatter(x, d.miou, label=lab, **kw)
    a2.scatter(x, d.frac_err * 100, **kw)
for ax in (a1, a2):
    ax.set_xticks(range(len(imgs))); ax.set_xticklabels(labels)
    ax.set_xlabel("Test image")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for j in range(1, len(imgs)):
        ax.axvline(j - 0.5, color=GRID, lw=0.8)
a1.set_title("Test mIoU per image (ferrite + martensite)", fontsize=11)
a1.set_ylabel("mIoU")
a2.axhline(0, color="#999999", lw=1)
a2.set_title("Martensite area-fraction error per image", fontsize=11)
a2.set_ylabel("Predicted − true martensite fraction (pp)")
fig.legend(*a1.get_legend_handles_labels(), loc="upper center", ncol=len(methods), frameon=False, fontsize=9)
fig.text(0.01, 0.01, "Same 7 internal-test images and ground truth for every method; ignore pixels excluded. "
         "Paper predictions taken from 2_ForResults_Presentation.\nDBGAN's training file contains these "
         "images, so its scores are not a held-out result.", fontsize=8, color=TEXT2)
fig.tight_layout(rect=(0, 0.06, 1, 0.93))
out = ROOT / "runs/paper_comparison.png"
fig.savefig(out); print(out)
