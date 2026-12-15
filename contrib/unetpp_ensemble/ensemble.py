"""Deep-ensemble evaluation (Mehrtash et al. 2020, IEEE TMI; Kirscher et al. 2026, arXiv 2605.18329).

Averages the TTA martensite probabilities of several trained runs. Member selection (greedy forward
selection with replacement off) and the martensite threshold are chosen on VALIDATION only; the test
split is scored once for the chosen ensemble.

  python ensemble.py runs/B0 agent_runs/b2_opus/exps/E01_ref_60ep ... --out runs/ensemble
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train import IGNORE, PALETTE, SPLITS, SEMDataset, build, predict

ROOT = Path(__file__).parent
from PIL import Image  # noqa: E402


def member_probs(run_dir: Path, split: str, dev):
    """Martensite probability maps (TTA) for every image of a split; cached as float16."""
    cache = run_dir / f"probs_{split}.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k].astype(np.float32) for k in d.files}
    cfg = json.loads((run_dir / "config.json").read_text())
    model = build(cfg, pretrained=False).to(dev)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=dev))
    model.eval()
    ds = SEMDataset(SPLITS[split], cfg)
    out = {}
    for (img, _), sid in zip(ds, ds.ids):
        out[sid] = predict(model, img[None].to(dev), tta=True)[0, 1].cpu().numpy()
    np.savez_compressed(cache, **{k: v.astype(np.float16) for k, v in out.items()})
    return out


def labels(split):
    return {s: np.array(Image.open(ROOT / "data/dp800/masks" / f"{s}.png")) for s in SPLITS[split]}


def metrics(probs: dict, labs: dict, thr=0.5):
    conf = np.zeros((2, 2), np.int64); errs = []
    for sid, lab in labs.items():
        v = lab != IGNORE
        pred = (probs[sid] >= thr).astype(np.int64)
        conf += np.bincount(2 * lab[v].astype(np.int64) + pred[v], minlength=4).reshape(2, 2)
        errs.append((pred[v] == 1).mean() - (lab[v] == 1).mean())
    iou = np.diag(conf) / (conf.sum(0) + conf.sum(1) - np.diag(conf))
    errs = np.array(errs)
    return dict(miou=float(iou.mean()), iou_ferrite=float(iou[0]), iou_martensite=float(iou[1]),
                pixel_acc=float(np.trace(conf) / conf.sum()), frac_mae=float(np.abs(errs).mean()),
                frac_bias=float(errs.mean()), frac_max_err=float(np.abs(errs).max()))


def mean_probs(members, names):
    return {sid: np.mean([members[n][sid] for n in names], 0) for sid in members[names[0]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="runs/ensemble")
    ap.add_argument("--max-members", type=int, default=7)
    ap.add_argument("--tune-threshold", action="store_true", help="pick martensite threshold on val")
    a = ap.parse_args()
    dev = torch.device("cuda")
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    names = [str(Path(r).as_posix()) for r in a.runs]
    val_l, test_l = labels("val"), labels("test")
    val = {n: member_probs(ROOT / n, "val", dev) for n in names}

    single = {n: metrics(val[n], val_l)["miou"] for n in names}
    for n, m in sorted(single.items(), key=lambda kv: -kv[1]):
        print(f"single  val mIoU {m:.4f}  {n}")

    # greedy forward selection on validation mIoU
    chosen, best = [], -1
    while len(chosen) < a.max_members:
        cand = [(metrics(mean_probs(val, chosen + [n]), val_l)["miou"], n) for n in names if n not in chosen]
        if not cand:
            break
        m, n = max(cand)
        if m <= best + 1e-5:
            break
        chosen.append(n); best = m
        print(f"+ {n}  -> val mIoU {m:.4f}")
    thr = 0.5
    if a.tune_threshold:
        p = mean_probs(val, chosen)
        grid = np.round(np.arange(0.35, 0.651, 0.025), 3)
        scores = {t: metrics(p, val_l, t)["miou"] for t in grid}
        thr = float(max(scores, key=scores.get))
        print("threshold scan (val):", {k: round(v, 4) for k, v in scores.items()}, "->", thr)

    res = {"members": chosen, "threshold": thr,
           "val_all_members": metrics(mean_probs(val, names), val_l),
           "val": metrics(mean_probs(val, chosen), val_l, thr)}
    test = {n: member_probs(ROOT / n, "test", dev) for n in chosen}
    tp = mean_probs(test, chosen)
    res["test"] = metrics(tp, test_l, thr)
    (out / "phase_maps/test").mkdir(parents=True, exist_ok=True)
    for sid, p in tp.items():
        Image.fromarray(PALETTE[(p >= thr).astype(np.int64)]).save(out / "phase_maps/test" / f"{sid}.png")
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("members", "threshold", "val", "test")}, indent=1))


if __name__ == "__main__":
    main()
