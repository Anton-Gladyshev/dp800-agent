"""Side-by-side figure: SEM | ground truth | prediction | error map, one row per test image."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
DATA = ROOT / "data/dp800"
run = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "runs/unetpp_r34")
tag = sys.argv[2] if len(sys.argv) > 2 else "test_tta"
PAL = np.array([[62, 38, 168], [20, 190, 184]], np.uint8)
S, PAD, HEAD = 320, 8, 40

ids = json.loads((DATA / "splits.json").read_text())[tag.split("_")[0]]
stats = pd.read_csv(run / f"per_image_{tag}.csv").set_index("id")
try:
    font = ImageFont.truetype("arial.ttf", 18); small = ImageFont.truetype("arial.ttf", 15)
except OSError:
    font = small = ImageFont.load_default()

cols = ["SEM image", "Ground truth", "U-Net++ prediction", "Errors"]
W = PAD + 4 * (S + PAD) + 210
H = HEAD + len(ids) * (S + PAD) + 60
canvas = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(canvas)
for j, c in enumerate(cols):
    d.text((PAD + j * (S + PAD) + S // 2, HEAD // 2), c, fill="black", font=font, anchor="mm")

for i, sid in enumerate(ids):
    img = np.array(Image.open(DATA / "images" / f"{sid}.png"))
    gt = np.array(Image.open(DATA / "masks" / f"{sid}.png"))
    pr_rgb = np.array(Image.open(run / "phase_maps" / tag / f"{sid}.png").convert("RGB"))
    pr = np.all(pr_rgb == PAL[1], -1).astype(np.uint8)
    ign = gt == 255
    gt_rgb = PAL[np.where(ign, 0, gt)]; gt_rgb[ign] = (255, 255, 255)
    err = np.full(gt.shape + (3,), 235, np.uint8)            # correct = light grey
    err[(gt == 0) & (pr == 1)] = (230, 60, 50)              # false martensite = red
    err[(gt == 1) & (pr == 0)] = (40, 110, 230)             # missed martensite = blue
    err[ign] = (255, 255, 255)
    panels = [np.stack([img] * 3, -1), gt_rgb, pr_rgb, err]
    y = HEAD + i * (S + PAD)
    for j, p in enumerate(panels):
        canvas.paste(Image.fromarray(p).resize((S, S), Image.NEAREST), (PAD + j * (S + PAD), y))
    r = stats.loc[sid]
    x = PAD + 4 * (S + PAD) + 4
    lines = [f"Image {sid[2:]}", f"mIoU  {r.miou:.3f}", f"IoU M {r.iou_martensite:.3f}",
             f"IoU F {r.iou_ferrite:.3f}", "", "Martensite %",
             f"GT    {100 * r.gt_martensite_frac:.1f}", f"Pred  {100 * r.pred_martensite_frac:.1f}",
             f"Err   {100 * (r.pred_martensite_frac - r.gt_martensite_frac):+.1f} pp"]
    for k, t in enumerate(lines):
        d.text((x, y + 10 + k * 22), t, fill="black", font=font if k == 0 else small)

ly = H - 40
legend = [((62, 38, 168), "Ferrite"), ((20, 190, 184), "Martensite"),
          ((230, 60, 50), "False martensite"), ((40, 110, 230), "Missed martensite"),
          ((255, 255, 255), "Ignore")]
x = PAD
for col, name in legend:
    d.rectangle([x, ly, x + 20, ly + 20], fill=col, outline="black")
    d.text((x + 28, ly + 10), name, fill="black", font=small, anchor="lm")
    x += 60 + int(d.textlength(name, font=small))
out = run / f"segmentation_{tag}.png"
canvas.save(out)
print(out)
