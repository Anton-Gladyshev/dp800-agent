"""Score the paper's nnU-Net and DBGAN test predictions with our metrics, next to our runs.

The paper's result folders (2_ForResults_Presentation/DBGAN_vs_nnUNET_512_withGTs_ConfMat/<n>)
hold GT, nnU-Net and DBGAN ("GAN_TOTAL") maps for the same 7 images as our internal test split.
Predicted "damage" pixels on ferrite/martensite ground truth count as errors; ignore pixels are skipped.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).parent
BASE = ROOT / "2_ForResults_Presentation/DBGAN_vs_nnUNET_512_withGTs_ConfMat"
PAPER_TO_OURS = {"27": "ts27", "28": "ts28", "29": "ts29", "30": "ts30", "31": "ts31", "32": "ts25", "33": "ts26"}
COLORS = np.array([[62, 38, 168], [20, 190, 184], [249, 251, 21]], float)  # ferrite, martensite, damage


def rgb_nearest(path):
    a = np.array(Image.open(path).convert("RGB"), float)
    d = ((a[..., None, :] - COLORS) ** 2).sum(-1)
    return d.argmin(-1)


def ours_pred(run, sid):
    a = np.array(Image.open(ROOT / run / "phase_maps/test" / f"{sid}.png").convert("RGB"), float)
    return ((a[..., None, :] - COLORS[:2]) ** 2).sum(-1).argmin(-1)


def score(pred_fn):
    conf = np.zeros((2, 3), np.int64)
    rows = []
    for pid, sid in PAPER_TO_OURS.items():
        gt = np.array(Image.open(ROOT / "data/dp800/masks" / f"{sid}.png"))
        pr = pred_fn(pid, sid)
        h, w = min(gt.shape[0], pr.shape[0]), min(gt.shape[1], pr.shape[1])
        gt, pr = gt[:h, :w], pr[:h, :w]
        v = gt != 255
        c = np.bincount(3 * gt[v].astype(int) + pr[v], minlength=6).reshape(2, 3)
        conf += c
        iou = [c[k, k] / (c[k].sum() + c[:, k].sum() - c[k, k]) for k in range(2)]
        rows.append(dict(img=sid, miou=np.mean(iou), gt_frac=(gt[v] == 1).mean(),
                         frac_err=(pr[v] == 1).mean() - (gt[v] == 1).mean()))
    iou = [conf[k, k] / (conf[k].sum() + conf[:, k].sum() - conf[k, k]) for k in range(2)]
    df = pd.DataFrame(rows)
    return dict(miou=np.mean(iou), iou_ferrite=iou[0], iou_martensite=iou[1],
                pixel_acc=(conf[0, 0] + conf[1, 1]) / conf.sum(),
                frac_mae=df.frac_err.abs().mean(), frac_max_err=df.frac_err.abs().max(),
                pred_damage_px_share=conf[:, 2].sum() / conf.sum()), df


def main(runs):
    methods = {
        "Paper nnU-Net": lambda pid, sid: rgb_nearest(BASE / pid / f"{pid}_nn.png"),
        "Paper DBGAN": lambda pid, sid: rgb_nearest(glob.glob(str(BASE / pid / f"{pid}_GAN_T*[!2].png"))[0]),
    }
    for r in runs:  # "label=path" or just a path
        label, run = r.split("=", 1) if "=" in r else (f"Ours {r}", r)
        methods[label] = (lambda run: lambda pid, sid: ours_pred(run, sid))(run)
    table, per, rows = {}, {}, []
    for name, fn in methods.items():
        s, df = score(fn)
        table[name] = s; per[name] = df.set_index("img").miou
        rows.append(df.assign(method=name))
    t = pd.DataFrame(table).T.round(4)
    print(t.to_string())
    print("\nper-image mIoU:\n", pd.DataFrame(per).round(3).to_string())
    (ROOT / "runs/paper_comparison.json").write_text(json.dumps(table, indent=1, default=float))
    pd.concat(rows).to_csv(ROOT / "runs/paper_comparison_per_image.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["runs/B0"])
