"""Score saved test phase maps with the team repo's metric code (dp800-agent/seg/metrics.py).

Run with the team repo's environment so its exact implementation is used:
  ../dp800-agent/.venv/Scripts/python score_with_team_metrics.py ../dp800-agent "label=run_dir" ...
Paper predictions (nnU-Net, DBGAN) are read from 2_ForResults_Presentation as in compare_paper.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
TEAM = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TEAM))
from seg.metrics import evaluate  # noqa: E402  (team implementation)

BASE = ROOT / "2_ForResults_Presentation/DBGAN_vs_nnUNET_512_withGTs_ConfMat"
PAPER_IDS = {"ts27": "27", "ts28": "28", "ts29": "29", "ts30": "30", "ts31": "31", "ts25": "32", "ts26": "33"}
COLORS = np.array([[62, 38, 168], [20, 190, 184], [249, 251, 21]], float)
TEST = json.loads((ROOT / "data/dp800/splits.json").read_text())["test"]


def nearest(path, ncol=3):
    a = np.array(Image.open(path).convert("RGB"), float)
    lab = ((a[..., None, :] - COLORS[:ncol]) ** 2).sum(-1).argmin(-1).astype(np.uint8)
    # a predicted "damage" pixel is neither ferrite nor martensite: count it as wrong for both classes
    lab[lab == 2] = 254
    return lab


def paper(kind):
    def f(sid):
        pid = PAPER_IDS[sid]
        if kind == "nn":
            return nearest(BASE / pid / f"{pid}_nn.png")
        return nearest(next(p for p in (BASE / pid).glob(f"{pid}_GAN_T*.png") if not p.stem.endswith("_512")))
    return f


def ours(run):
    return lambda sid: nearest(ROOT / run / "phase_maps/test" / f"{sid}.png", ncol=2)


def score(fn):
    gts, preds = [], []
    for sid in TEST:
        gt = np.array(Image.open(ROOT / "data/dp800/masks" / f"{sid}.png"))
        pr = fn(sid)
        h, w = min(gt.shape[0], pr.shape[0]), min(gt.shape[1], pr.shape[1])
        gt, pr = gt[:h, :w], pr[:h, :w]
        # team confusion() expects predictions in {0,1}; map "damage" predictions to the wrong class
        pr = np.where(pr == 254, 1 - np.minimum(gt, 1), pr).astype(np.int64)
        gts.append(gt); preds.append(pr)
    return evaluate(gts, preds, TEST)


methods = {"Paper nnU-Net": paper("nn"), "Paper DBGAN (leaked)": paper("gan")}
for arg in sys.argv[2:]:
    label, run = arg.split("=", 1)
    methods[label] = ours(run)

rows = {}
for name, fn in methods.items():
    r = score(fn)
    d = r["diagnostics"]
    rows[name] = dict(miou=r["miou"], iou_ferrite=r["iou"]["0"], iou_martensite=r["iou"]["1"],
                      prec_martensite=r["precision"]["1"], rec_martensite=r["recall"]["1"],
                      frac_mae_pp=r["frac_mae_pp"], frac_bias_pp=r["frac_bias_pp"],
                      err_rate_boundary=d["error_rate_boundary_band"], err_rate_interior=d["error_rate_interior"],
                      share_err_boundary=d["share_of_errors_in_boundary_band"],
                      small_island_recall=d["small_island_recall"])
hdr = list(next(iter(rows.values())))
print(f"{'method':28s}" + "".join(f"{h[:14]:>15s}" for h in hdr))
for n, r in rows.items():
    print(f"{n:28s}" + "".join(f"{r[h]:15.4f}" for h in hdr))
(ROOT / "runs/team_metrics_test.json").write_text(json.dumps(rows, indent=1))
