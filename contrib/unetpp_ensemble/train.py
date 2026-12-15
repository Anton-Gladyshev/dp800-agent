"""Config-driven segmentation training for the DP800 benchmark (used by B0-B3).

Defaults reproduce the B0 U-Net++/ResNet34 baseline. Every knob the agent may change
lives in DEFAULTS; anything else is rejected by validate_config().

  python train.py --config configs/b0_unetpp_r34.json --out runs/x            # val only
  python train.py --config ... --out runs/x --test                           # also held-out test
  python train.py --eval-only --out runs/x --test                            # re-evaluate best.pt
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).parent
DATA = ROOT / "data/dp800"
IGNORE = 255
NC = 2  # 0 ferrite, 1 martensite
PALETTE = np.array([[62, 38, 168], [20, 190, 184]], np.uint8)

ARCHS = ["Unet", "UnetPlusPlus", "FPN", "DeepLabV3Plus", "MAnet", "Linknet", "PAN", "UPerNet", "Segformer"]
ENCODERS = ["resnet18", "resnet34", "resnet50", "resnext50_32x4d", "se_resnext50_32x4d",
            "efficientnet-b3", "efficientnet-b4", "timm-efficientnet-b3", "timm-efficientnet-b4",
            "timm-skresnet34", "mit_b1", "mit_b2", "mit_b3",
            "tu-convnext_tiny", "tu-regnety_040", "tu-efficientnetv2_s"]

DEFAULTS = {
    # model
    "arch": "UnetPlusPlus", "encoder": "resnet34", "encoder_weights": "imagenet",
    "decoder_attention": False,          # scSE attention in Unet/Unet++ decoder
    # optimisation
    "epochs": 150, "batch_size": 8, "crop": 384, "repeats": 2,
    "optimizer": "adamw", "lr": 3e-4, "weight_decay": 1e-4, "encoder_lr_mult": 1.0,
    "scheduler": "onecycle", "warmup_frac": 0.05, "grad_clip": 0.0, "ema_decay": 0.0,
    # loss (weights of a sum; 0 disables a term)
    "ce_weight": 1.0, "dice_weight": 1.0, "focal_weight": 0.0, "lovasz_weight": 0.0,
    "tversky_weight": 0.0, "tversky_alpha": 0.5, "class_weights": [1.0, 1.0],
    "label_smoothing": 0.0,
    "boundary_weight": 0.0, "boundary_width": 3,  # extra CE weight on pixels within width px of GT boundary
    "boundary_soft_width": 0,  # >0: soft CE targets (local label average) within this many px of a boundary
    # augmentation
    "aug_rot_flip": True, "aug_brightness": 0.2, "aug_contrast": 0.1, "aug_gamma": [0.8, 1.25],
    "aug_noise_prob": 0.3, "aug_blur_prob": 0.0, "aug_scale": [1.0, 1.0],
    # preprocessing / inference
    "clahe": False, "tta": True, "martensite_threshold": 0.5,
    # bookkeeping
    "val_every": 5, "seed": 42,
}


def validate_config(cfg: dict) -> dict:
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    c = {**copy.deepcopy(DEFAULTS), **cfg}
    chk = [
        (c["arch"] in ARCHS, f"arch must be one of {ARCHS}"),
        (c["encoder"] in ENCODERS, f"encoder must be one of {ENCODERS}"),
        (c["encoder_weights"] in ("imagenet", None), "encoder_weights: 'imagenet' or null"),
        (1 <= c["epochs"] <= 300, "epochs in [1,300]"),
        (1 <= c["batch_size"] <= 32, "batch_size in [1,32]"),
        (c["crop"] % 32 == 0 and 128 <= c["crop"] <= 512, "crop: multiple of 32 in [128,512]"),
        (1 <= c["repeats"] <= 8, "repeats in [1,8]"),
        (c["optimizer"] in ("adamw", "sgd"), "optimizer: adamw|sgd"),
        (1e-6 <= c["lr"] <= 1e-1, "lr in [1e-6,1e-1]"),
        (c["scheduler"] in ("onecycle", "cosine", "poly", "constant"), "scheduler: onecycle|cosine|poly|constant"),
        (0 <= c["ema_decay"] < 1, "ema_decay in [0,1)"),
        (len(c["class_weights"]) == 2, "class_weights: [ferrite, martensite]"),
        (0 <= c["label_smoothing"] < 0.5, "label_smoothing in [0,0.5)"),
        (1 <= c["boundary_width"] <= 10, "boundary_width in [1,10]"),
        (0 <= c["boundary_soft_width"] <= 6, "boundary_soft_width in [0,6]"),
        (len(c["aug_gamma"]) == 2 and len(c["aug_scale"]) == 2, "aug_gamma/aug_scale: [lo, hi]"),
        (0.5 <= c["aug_scale"][0] <= c["aug_scale"][1] <= 2.0, "aug_scale within [0.5,2]"),
        (0.05 <= c["martensite_threshold"] <= 0.95, "martensite_threshold in [0.05,0.95]"),
        (sum(c[k] for k in ("ce_weight", "dice_weight", "focal_weight", "lovasz_weight", "tversky_weight")) > 0,
         "at least one loss weight must be > 0"),
    ]
    errs = [m for ok, m in chk if not ok]
    if errs:
        raise ValueError("; ".join(errs))
    return c


# ---------------------------------------------------------------- data
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def worker_init(_):
    np.random.seed(torch.initial_seed() % 2**32)


def clahe_img(img):
    from skimage import exposure
    return exposure.equalize_adapthist(img, clip_limit=0.01).astype(np.float32)


def load(sid, clahe=False):
    img = np.array(Image.open(DATA / "images" / f"{sid}.png"), np.float32) / 255.0
    if clahe:
        img = clahe_img(img)
    lab = np.array(Image.open(DATA / "masks" / f"{sid}.png"), np.int64)
    return img, lab


class SEMDataset(Dataset):
    def __init__(self, ids, cfg, train=False):
        self.items = [load(s, cfg["clahe"]) for s in ids]
        self.ids, self.c, self.train = ids, cfg, train

    def __len__(self):
        return len(self.items) * (self.c["repeats"] if self.train else 1)

    def __getitem__(self, i):
        img, lab = self.items[i % len(self.items)]
        c = self.c
        if self.train:
            s = np.random.uniform(*c["aug_scale"])
            crop = c["crop"]
            src = int(round(crop / s))
            h, w = img.shape
            src = min(src, h, w)
            y, x = np.random.randint(0, h - src + 1), np.random.randint(0, w - src + 1)
            img, lab = img[y:y + src, x:x + src], lab[y:y + src, x:x + src]
            if src != crop:
                img = np.array(Image.fromarray(img).resize((crop, crop), Image.BILINEAR))
                lab = np.array(Image.fromarray(lab.astype(np.uint8)).resize((crop, crop), Image.NEAREST), np.int64)
            if c["aug_rot_flip"]:
                k = np.random.randint(4)
                img, lab = np.rot90(img, k), np.rot90(lab, k)
                if np.random.rand() < 0.5:
                    img, lab = img[:, ::-1], lab[:, ::-1]
            img = img * np.random.uniform(1 - c["aug_brightness"], 1 + c["aug_brightness"]) \
                + np.random.uniform(-c["aug_contrast"], c["aug_contrast"])
            img = np.clip(img, 0, 1) ** np.random.uniform(*c["aug_gamma"])
            if np.random.rand() < c["aug_blur_prob"]:
                img = ndimage.gaussian_filter(img, np.random.uniform(0.5, 1.5))
            if np.random.rand() < c["aug_noise_prob"]:
                img = img + np.random.normal(0, 0.02, img.shape)
            img = np.clip(img, 0, 1)
        img = (img - 0.5) / 0.25
        return torch.from_numpy(np.ascontiguousarray(img, np.float32))[None], \
            torch.from_numpy(np.ascontiguousarray(lab))


# ---------------------------------------------------------------- model / loss
def build(cfg, pretrained=True):
    kw = dict(encoder_name=cfg["encoder"], encoder_weights=cfg["encoder_weights"] if pretrained else None,
              in_channels=1, classes=NC)
    if cfg["decoder_attention"] and cfg["arch"] in ("Unet", "UnetPlusPlus"):
        kw["decoder_attention_type"] = "scse"
    return getattr(smp, cfg["arch"])(**kw)


def boundary_mask(y, width):
    """1 for valid pixels within `width` px of a ferrite/martensite boundary."""
    m = (y == 1).float().unsqueeze(1)
    k = 2 * width + 1
    dil = F.max_pool2d(m, k, 1, width)
    ero = -F.max_pool2d(-m, k, 1, width)
    return ((dil - ero) > 0).squeeze(1) & (y != IGNORE)


class Criterion:
    def __init__(self, c, device):
        self.c = c
        self.cw = torch.tensor(c["class_weights"], dtype=torch.float32, device=device)
        self.dice = smp.losses.DiceLoss("multiclass", ignore_index=IGNORE)
        self.focal = smp.losses.FocalLoss("multiclass", ignore_index=IGNORE)
        self.lovasz = smp.losses.LovaszLoss("multiclass", ignore_index=IGNORE)
        self.tversky = smp.losses.TverskyLoss("multiclass", ignore_index=IGNORE,
                                              alpha=c["tversky_alpha"], beta=1 - c["tversky_alpha"])

    def __call__(self, o, y):
        c, loss = self.c, 0.0
        if c["ce_weight"] or c["boundary_weight"]:
            valid = (y != IGNORE).float()
            if c["boundary_soft_width"]:
                # Boundary Uncertainty (Yeung et al. 2021, arXiv 2111.00533): soft targets only in a
                # band around phase boundaries, hard targets elsewhere
                t = y.clone(); t[t == IGNORE] = 0
                oh = F.one_hot(t, NC).permute(0, 3, 1, 2).float() * valid.unsqueeze(1)
                k = 2 * c["boundary_soft_width"] + 1
                num = F.avg_pool2d(oh, k, 1, k // 2, count_include_pad=False)
                den = F.avg_pool2d(valid.unsqueeze(1), k, 1, k // 2, count_include_pad=False).clamp(min=1e-6)
                band = boundary_mask(y, c["boundary_soft_width"]).unsqueeze(1)
                tgt = torch.where(band, num / den, oh)
                ce = -(tgt * self.cw.view(1, -1, 1, 1) * F.log_softmax(o, 1)).sum(1)
            else:
                ce = F.cross_entropy(o, y, weight=self.cw, ignore_index=IGNORE,
                                     label_smoothing=c["label_smoothing"], reduction="none")
            w = valid.clone()
            if c["boundary_weight"]:
                w = w + c["boundary_weight"] * boundary_mask(y, c["boundary_width"]).float()
            loss = loss + max(c["ce_weight"], 1e-8) * (ce * w).sum() / valid.sum().clamp(min=1)
        if c["dice_weight"]:
            loss = loss + c["dice_weight"] * self.dice(o, y)
        if c["focal_weight"]:
            loss = loss + c["focal_weight"] * self.focal(o, y)
        if c["lovasz_weight"]:
            loss = loss + c["lovasz_weight"] * self.lovasz(o, y)
        if c["tversky_weight"]:
            loss = loss + c["tversky_weight"] * self.tversky(o, y)
        return loss


# ---------------------------------------------------------------- inference / metrics
@torch.no_grad()
def predict(model, img, tta=False):
    _, _, h, w = img.shape
    ph, pw = (-h) % 32, (-w) % 32
    x = F.pad(img, (0, pw, 0, ph), mode="reflect")
    with torch.autocast("cuda", dtype=torch.float16):
        if not tta:
            p = model(x).float().softmax(1)
        else:
            p = 0
            for k in range(4):
                for flip in (False, True):
                    xi = torch.rot90(x, k, (2, 3)); xi = xi.flip(3) if flip else xi
                    o = model(xi).float().softmax(1)
                    o = o.flip(3) if flip else o
                    p = p + torch.rot90(o, -k, (2, 3))
            p = p / 8
    return p[..., :h, :w]


def evaluate(model, ds, device, tta, thr=0.5, save_dir=None):
    model.eval()
    conf = np.zeros((NC, NC), np.int64)
    rows = []
    bnd_err = tot_err = 0
    for (img, lab), sid in zip(ds, ds.ids):
        prob = predict(model, img[None].to(device), tta)[0, 1].cpu().numpy()
        pred = (prob >= thr).astype(np.int64)
        lab = lab.numpy(); v = lab != IGNORE
        c = np.bincount(NC * lab[v] + pred[v], minlength=NC * NC).reshape(NC, NC)
        conf += c
        iou = np.diag(c) / (c.sum(0) + c.sum(1) - np.diag(c) + 1e-9)
        gt_mf, pr_mf = (lab[v] == 1).mean(), (pred[v] == 1).mean()
        err = (pred != lab) & v
        bm = boundary_mask(torch.from_numpy(lab)[None], 2)[0].numpy()
        bnd_err += (err & bm).sum(); tot_err += err.sum()
        rows.append(dict(id=sid, iou_ferrite=iou[0], iou_martensite=iou[1], miou=iou.mean(),
                         acc=np.diag(c).sum() / c.sum(), gt_martensite_frac=gt_mf,
                         pred_martensite_frac=pr_mf, frac_err=pr_mf - gt_mf, abs_frac_err=abs(pr_mf - gt_mf),
                         false_martensite_px=int(c[0, 1]), missed_martensite_px=int(c[1, 0])))
        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(PALETTE[pred]).save(save_dir / f"{sid}.png")
    iou = np.diag(conf) / (conf.sum(0) + conf.sum(1) - np.diag(conf))
    df = pd.DataFrame(rows)
    s = dict(miou=iou.mean(), iou_ferrite=iou[0], iou_martensite=iou[1],
             pixel_acc=np.diag(conf).sum() / conf.sum(),
             dice_martensite=2 * conf[1, 1] / (conf[1].sum() + conf[:, 1].sum()),
             mean_img_miou=df.miou.mean(), frac_mae=df.abs_frac_err.mean(), frac_bias=df.frac_err.mean(),
             frac_max_err=df.abs_frac_err.max(),
             false_to_missed_ratio=conf[0, 1] / max(conf[1, 0], 1),
             err_within_2px_of_boundary=bnd_err / max(tot_err, 1))
    return {k: float(v) for k, v in s.items()}, df


# ---------------------------------------------------------------- training
def make_sched(opt, c, steps):
    if c["scheduler"] == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in opt.param_groups],
                                                   total_steps=steps, pct_start=c["warmup_frac"])
    warm = max(1, int(c["warmup_frac"] * steps))

    def f(t):
        if t < warm:
            return (t + 1) / warm
        r = (t - warm) / max(1, steps - warm)
        return {"cosine": 0.5 * (1 + math.cos(math.pi * r)), "poly": (1 - r) ** 0.9, "constant": 1.0}[c["scheduler"]]
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def train(c, out, dev, val_ds):
    seed_all(c["seed"])
    model = build(c).to(dev)
    tr_ds = SEMDataset(SPLITS["train"], c, train=True)
    dl = DataLoader(tr_ds, c["batch_size"], shuffle=True, num_workers=2, drop_last=True, pin_memory=True,
                    persistent_workers=True, worker_init_fn=worker_init)
    enc = list(model.encoder.parameters()); enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    groups = [{"params": enc, "lr": c["lr"] * c["encoder_lr_mult"]}, {"params": rest, "lr": c["lr"]}]
    opt = torch.optim.AdamW(groups, weight_decay=c["weight_decay"]) if c["optimizer"] == "adamw" else \
        torch.optim.SGD(groups, momentum=0.9, nesterov=True, weight_decay=c["weight_decay"])
    steps = c["epochs"] * len(dl)
    sched = make_sched(opt, c, steps)
    scaler = torch.amp.GradScaler()
    crit = Criterion(c, dev)
    # use_buffers=True: the EMA copy must also track BatchNorm running stats, otherwise it
    # evaluates with the initial (mean 0, var 1) stats and predicts almost only ferrite
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(c["ema_decay"]),
        use_buffers=True) if c["ema_decay"] else None
    best, best_ep, log, t0 = -1, 0, [], time.time()
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1, c["epochs"] + 1):
        model.train(); tl = 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                o = model(x)
            loss = crit(o.float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {ep}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if c["grad_clip"]:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            scaler.step(opt); scaler.update(); sched.step()
            if ema:
                ema.update_parameters(model)
            tl += loss.item()
        rec = dict(epoch=ep, loss=tl / len(dl), time_s=time.time() - t0)
        if ep % c["val_every"] == 0 or ep == c["epochs"]:
            m = ema.module if ema else model
            s, _ = evaluate(m, val_ds, dev, tta=False, thr=c["martensite_threshold"])
            rec.update({f"val_{k}": v for k, v in s.items()})
            if s["miou"] > best:
                best, best_ep = s["miou"], ep
                torch.save(m.state_dict(), out / "best.pt")
            print(f"ep {ep:3d} loss {rec['loss']:.4f} val mIoU {s['miou']:.4f} M-IoU {s['iou_martensite']:.4f} "
                  f"fracMAE {s['frac_mae']:.4f} best {best:.4f}@{best_ep} [{rec['time_s'] / 60:.1f} min]", flush=True)
        log.append(rec)
        pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    return dict(train_time_s=time.time() - t0, best_epoch=best_ep,
                sec_per_epoch=(time.time() - t0) / c["epochs"],
                peak_gpu_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                final_train_loss=log[-1]["loss"])


SPLITS = json.loads((DATA / "splits.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="JSON file with overrides of DEFAULTS")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true", help="also evaluate the held-out test split")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    if a.eval_only:
        c = json.loads((out / "config.json").read_text())
    else:
        c = validate_config(json.loads(Path(a.config).read_text()) if a.config else {})
        (out / "config.json").write_text(json.dumps(c, indent=1))
    val_ds = SEMDataset(SPLITS["val"], c)
    res = {} if a.eval_only else train(c, out, dev, val_ds)
    model = build(c, pretrained=False).to(dev)
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    splits = [("val", val_ds)] + ([("test", SEMDataset(SPLITS["test"], c))] if a.test else [])
    for name, ds in splits:
        s, df = evaluate(model, ds, dev, c["tta"], c["martensite_threshold"], save_dir=out / "phase_maps" / name)
        df.to_csv(out / f"per_image_{name}.csv", index=False)
        res[name] = s
        print(name, {k: round(v, 4) for k, v in s.items()}, flush=True)
    prev = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() and a.eval_only else {}
    (out / "results.json").write_text(json.dumps({**prev, **res}, indent=1))


if __name__ == "__main__":
    main()
