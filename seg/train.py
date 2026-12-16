"""Train/evaluate one candidate config over the fixed seeds. Used by every arm."""
from __future__ import annotations

import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from . import config as C
from . import ledger
from .decision import diagnostic_means
from .data import CropSampler, data_signature, dataset_stats, load_split
from .infer import predict_sample
from .metrics import evaluate
from .model import build_loss, build_model


class _Stream(torch.utils.data.IterableDataset):
    def __init__(self, samples, cfg, stats, seed, batch, extra=None):
        self.samples, self.cfg, self.stats, self.seed, self.batch = samples, cfg, stats, seed, batch
        self.extra = extra

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0])
        s = CropSampler(self.samples, self.cfg, self.stats, rng, self.extra)
        while True:
            x, y = s.batch(self.batch)
            yield torch.from_numpy(x), torch.from_numpy(y)


def _lr_lambda(name, steps):
    if name == "cosine":
        return lambda i: 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps))
    if name == "poly":
        return lambda i: (1 - min(i, steps) / steps) ** 0.9
    return lambda i: 1.0


def _optimizer(cfg, params):
    o = cfg["optim"]
    if o["name"] == "sgd":
        return torch.optim.SGD(params, lr=o["lr"], momentum=0.9, weight_decay=o["weight_decay"], nesterov=True)
    return torch.optim.AdamW(params, lr=o["lr"], weight_decay=o["weight_decay"])


def evaluate_model(model, samples, cfg, stats, device, n_classes) -> dict:
    model.eval()
    preds = [predict_sample(model, s, cfg, stats, device, n_classes) for s in samples]
    res = evaluate([s.mask for s in samples], preds, [s.name for s in samples], n_classes)
    model.train()
    return res


def train_one_seed(cfg: dict, seed: int, data: dict, device: str, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_classes = len(cfg["data"]["classes"])
    stats = dataset_stats(data["train"]) if cfg["input"]["normalize"] == "dataset" else None
    b = cfg["budget"]
    model = build_model(cfg, n_classes).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    loss_fn = build_loss(cfg).to(device)
    opt = _optimizer(cfg, model.parameters())
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg["optim"]["scheduler"], b["steps"]))
    nw = int(b.get("num_workers", 0))
    per = max(1, b["batch_size"] // max(nw, 1)) if nw else b["batch_size"]
    dl = torch.utils.data.DataLoader(_Stream(data["train"], cfg, stats, seed, per, data.get("train_extra")), batch_size=None,
                                     num_workers=nw, persistent_workers=nw > 0, prefetch_factor=4 if nw else None)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, best_res, history = -1.0, None, None, []
    it = iter(dl)
    t0 = time.time()
    model.train()
    for step in range(1, b["steps"] + 1):
        xs, ys = [], []
        got = 0
        while got < b["batch_size"]:  # workers yield small batches; assemble the full one
            x, y = next(it)
            xs.append(x); ys.append(y); got += len(x)
        x = torch.cat(xs)[: b["batch_size"]].to(device, non_blocking=True)
        y = torch.cat(ys)[: b["batch_size"]].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = loss_fn(model(x), y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % b["val_every"] == 0 or step == b["steps"]:
            r = evaluate_model(model, data["val"], cfg, stats, device, n_classes)
            lv = loss.item()
            history.append({"step": step, "loss": lv, "val_miou": r["miou"],
                            "val_frac_mae_pp": r["frac_mae_pp"], **diagnostic_means([r])})
            log(f"  seed {seed} step {step}/{b['steps']} loss {lv:.4f} val mIoU {r['miou']:.4f}")
            if best_res is None or r["miou"] > best:
                best, best_res = r["miou"], r
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return {"seed": seed, "parameters": parameters, "val": best_res, "history": history, "train_seconds": time.time() - t0,
            "state": best_state, "stats": stats}


def run_candidate(cfg: dict, arm: str, tag: str, runs_dir: str = "runs", meta: dict | None = None,
                  device: str | None = None, save_weights: bool = True, log=print, record: bool = True) -> dict:
    """Train cfg over all seeds, write runs/<arm>/<tag>/, append to the ledger, return the summary."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(runs_dir) / arm / tag
    out.mkdir(parents=True, exist_ok=True)
    C.save(cfg, out / "config.yaml")
    t0 = time.time()
    summary = {"arm": arm, "architecture": cfg["model"]["arch"], "tag": tag, "fingerprint": C.fingerprint(cfg), "status": "ok", "meta": meta or {}}
    gpu = device.startswith("cuda") and torch.cuda.is_available()
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    try:
        summary["data_signature"] = data_signature(cfg)
        if os.environ.get("DP800_REQUIRE_CUDA") == "1" and (not device.startswith("cuda") or not torch.cuda.is_available()):
            raise RuntimeError("DP800_REQUIRE_CUDA=1 requires a CUDA training worker")
        data = load_split(cfg)
        seeds = []
        for s in cfg["seeds"]:
            r = train_one_seed(cfg, s, data, device, log)
            # Always keep each selected checkpoint, including legacy callers passing save_weights=False.
            torch.save({"state": r["state"], "stats": r["stats"]}, out / f"weights_seed{s}.pt")
            r.pop("state"); r.pop("stats")
            seeds.append(r)
        summary["parameters"] = seeds[0]["parameters"]
        m = np.array([r["val"]["miou"] for r in seeds])
        f = np.array([r["val"]["frac_mae_pp"] for r in seeds])
        summary.update({
            "val_miou_mean": float(m.mean()), "val_miou_std": float(m.std(ddof=1)) if len(m) > 1 else 0.0,
            "val_miou_seeds": m.tolist(),
            "val_frac_mae_mean": float(f.mean()),
            **diagnostic_means([r["val"] for r in seeds]),
            "val_iou_per_class": {k: float(np.mean([r["val"]["iou"][k] for r in seeds])) for k in seeds[0]["val"]["iou"]},
            "diagnostics": seeds[int(np.argsort(m)[len(m) // 2])]["val"]["diagnostics"],  # median seed
        })
        (out / "seeds.json").write_text(json.dumps(seeds, indent=1, default=float))
    except Exception as e:  # a failed candidate is a result too (the agent sees the error)
        summary.update({"status": "failed", "error": f"{type(e).__name__}: {e}"})
        (out / "error.txt").write_text(traceback.format_exc())
        log(f"[{arm}/{tag}] FAILED: {summary['error']}")
    summary["wall_seconds"] = time.time() - t0
    summary["device"] = device
    summary["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if gpu else None
    summary["gpu_name"] = torch.cuda.get_device_name(device) if gpu else None
    summary["torch_version"] = str(torch.__version__)
    summary["job_id"] = os.environ.get("SLURM_JOB_ID")
    tmp = out / f".summary-{os.getpid()}.tmp"
    tmp.write_text(json.dumps(summary, indent=1, default=float))
    tmp.replace(out / "summary.json")
    if record:
        ledger.append(runs_dir, {"kind": "trial", **{k: v for k, v in summary.items() if k != "diagnostics"}})
    return summary
