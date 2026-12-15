"""B2: single-LLM research agent that improves the DP800 segmentation model.

The agent (one Claude model for every step) reads validation diagnostics and the
literature, proposes configuration changes, runs them on the local GPU through
train.py, and finally selects one model. The held-out test split is never shown
to the agent; the harness evaluates it only for the selected run.

  python agent/run_agent.py --name b2_opus --gpu-budget-min 360 --max-experiments 12
  python agent/run_agent.py --resume agent_runs/b2_opus          # continue after a crash

Credentials: `ant auth login` or ANTHROPIC_API_KEY.
"""
import argparse
import base64
import io
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import anthropic
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "agent"))
import literature  # noqa: E402
from train import ARCHS, DEFAULTS, ENCODERS, validate_config  # noqa: E402

PY = sys.executable
B0_DIR = ROOT / "runs/B0"
PALETTE = np.array([[62, 38, 168], [20, 190, 184]], np.uint8)

# USD per 1M tokens: input, output, cache write (5 min), cache read. Estimates; check current pricing.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0, 5.0, 0.20),
    "claude-sonnet-5-5": (2.0, 10.0, 2.5, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
    "claude-fable-5-2": (8.0, 40.0, 10.0, 0.20),
}

# ---------------------------------------------------------------- prompts
CONFIG_DOC = {
    "arch": f"one of {ARCHS}",
    "encoder": f"one of {ENCODERS} (ImageNet-pretrained; 'mit_*' are SegFormer transformers, 'tu-*' are timm)",
    "encoder_weights": "'imagenet' or null (random init)",
    "decoder_attention": "bool, scSE attention in Unet/UnetPlusPlus decoder",
    "epochs, batch_size, crop, repeats": "training length; crop = random square patch (multiple of 32, <=512); "
                                         "repeats = random crops per image per epoch",
    "optimizer, lr, weight_decay, encoder_lr_mult": "adamw|sgd; encoder lr = lr * encoder_lr_mult",
    "scheduler, warmup_frac": "onecycle|cosine|poly|constant",
    "grad_clip, ema_decay": "0 disables; ema_decay e.g. 0.999 evaluates an EMA of the weights",
    "ce_weight, dice_weight, focal_weight, lovasz_weight, tversky_weight, tversky_alpha":
        "loss = weighted sum (multiclass, ignore pixels excluded); tversky_alpha weights false positives",
    "class_weights": "[ferrite, martensite] CE class weights",
    "label_smoothing": "CE label smoothing",
    "boundary_weight, boundary_width": "extra CE weight on pixels within boundary_width px of a phase boundary",
    "aug_rot_flip, aug_brightness, aug_contrast, aug_gamma, aug_noise_prob, aug_blur_prob, aug_scale":
        "augmentation; aug_scale=[lo,hi] random zoom of the crop",
    "clahe": "bool, CLAHE contrast normalisation of every input image",
    "tta": "bool, 8-fold rot/flip test-time augmentation at final evaluation",
    "martensite_threshold": "probability threshold for martensite at evaluation (0.5 = argmax)",
    "seed": "random seed (keep 42 unless studying variance)",
}

SYSTEM = f"""You are a materials-informatics research agent. Your job is to improve a deep-learning model that
segments scanning-electron-microscope (SEM) images of DP800 dual-phase steel into ferrite and martensite,
by running experiments, reading the literature, and reasoning from validation results.

## Data
- Grayscale SEM images, about 512x512 px, labels: 0 = ferrite (matrix, darker, smooth), 1 = martensite
  (brighter, textured islands and films along grain boundaries), 255 = ignore (voids/damage, a few %).
- Splits are fixed: 144 training images, 20 validation images, and a held-out internal test set that you
  never see. Selection must be made on validation only.
- Martensite is about 15-47% of pixels per image. Annotation is manual, so boundaries carry 1-3 px of label noise.

## Metrics (validation)
miou (primary), iou_ferrite, iou_martensite, pixel_acc, dice_martensite, frac_mae (mean absolute error of the
martensite area fraction per image, a key materials quantity), frac_bias (signed; > 0 means martensite is
over-predicted), false_to_missed_ratio (false martensite px / missed martensite px),
err_within_2px_of_boundary (share of errors that lie on phase boundaries).

## What you can change
Experiments are defined by overrides of the default (B0) configuration. Allowed keys and meanings:
{json.dumps(CONFIG_DOC, indent=1)}
Defaults (B0): {json.dumps(DEFAULTS)}

## Compute
One laptop GPU with 6 GB memory. B0 (U-Net++/ResNet34, batch 8, crop 384, repeats 2) takes about 15 s per
epoch; 150 epochs about 37 min. Larger encoders, larger crops or batches are slower and may run out of
memory (the run then fails and you lose that time). Use shorter screening runs to compare ideas cheaply,
then a longer run for the most promising configuration. Note that shorter runs are not directly comparable
with the 150-epoch B0; compare against a matching short reference when it matters.
Budgets are hard limits and are reported after every experiment.

## How to work
1. Start from the B0 diagnostics. Form hypotheses about what limits performance.
2. Use search_literature to ground ideas (architectures, losses, augmentation for microstructure / SEM
   segmentation). Cite what you rely on in each experiment's `evidence`.
3. Run experiments with run_experiment. Change one idea at a time unless you have a reason to combine.
   Use inspect_run and view_errors to understand failures.
4. Watch for overfitting to the 20 validation images: differences below about 0.003 mIoU are within noise.
5. When the budget is nearly used, or further gains look unlikely, call finish with the run you would ship
   (it may be B0) and a short summary of what worked, what did not, and why.
Be concise in your text; spend effort on reasoning and on choosing informative experiments."""

TOOLS = [
    {"name": "get_history",
     "description": "List all experiments so far (including B0): config changes vs B0, validation metrics, "
                    "time used, status, and remaining budget.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "run_experiment",
     "description": "Train a model with the given config overrides of B0 on the GPU and return validation "
                    "metrics, the validation curve and per-image validation results. Blocks until training "
                    "ends (minutes). Fails fast on an invalid config.",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string", "description": "short slug, e.g. 'boundary_loss_w2'"},
         "hypothesis": {"type": "string", "description": "what you expect and why"},
         "evidence": {"type": "string", "description": "validation evidence and/or literature (with titles) "
                                                       "motivating this experiment"},
         "config_overrides": {"type": "object", "description": "keys of the B0 config to change"}},
         "required": ["name", "hypothesis", "evidence", "config_overrides"], "additionalProperties": False}},
    {"name": "inspect_run",
     "description": "Detailed results of one run: full config, the validation curve by epoch, training "
                    "loss, and per-image validation metrics.",
     "input_schema": {"type": "object", "properties": {"run_id": {"type": "string"}},
                      "required": ["run_id"], "additionalProperties": False}},
    {"name": "view_errors",
     "description": "Show validation images of a run as pictures: SEM | ground truth | prediction | error map "
                    "(red = false martensite, blue = missed martensite, white = ignore). Max 4 images.",
     "input_schema": {"type": "object", "properties": {
         "run_id": {"type": "string"},
         "image_ids": {"type": "array", "items": {"type": "string"},
                       "description": "validation ids such as 'tr12'; omit for the 3 worst by mIoU"}},
         "required": ["run_id"], "additionalProperties": False}},
    {"name": "search_literature",
     "description": "Search Semantic Scholar (arXiv fallback) and return titles, years, venues, citation "
                    "counts and abstracts.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string"}, "max_results": {"type": "integer", "minimum": 1, "maximum": 10}},
         "required": ["query"], "additionalProperties": False}},
    {"name": "finish",
     "description": "End the study: select the run to ship (chosen on validation) and summarise findings.",
     "input_schema": {"type": "object", "properties": {
         "selected_run_id": {"type": "string"},
         "summary": {"type": "string", "description": "what worked, what did not, why; limitations"}},
         "required": ["selected_run_id", "summary"], "additionalProperties": False}},
]
for t in TOOLS:
    t["eager_input_streaming"] = True


# ---------------------------------------------------------------- helpers
def r4(x):
    return round(float(x), 4)


def compact_metrics(s):
    keys = ["miou", "iou_ferrite", "iou_martensite", "dice_martensite", "frac_mae", "frac_bias",
            "false_to_missed_ratio", "err_within_2px_of_boundary"]
    return {k: r4(s[k]) for k in keys if k in s}


def config_diff(cfg):
    return {k: v for k, v in cfg.items() if DEFAULTS.get(k) != v}


def per_image_table(run_dir, split="val"):
    df = pd.read_csv(run_dir / f"per_image_{split}.csv")
    cols = ["id", "miou", "iou_martensite", "gt_martensite_frac", "pred_martensite_frac", "frac_err"]
    return df[cols].round(4).to_dict(orient="records")


def curve(run_dir):
    df = pd.read_csv(run_dir / "train_log.csv")
    v = df.dropna(subset=["val_miou"]) if "val_miou" in df else df.iloc[0:0]
    return {"val_miou_by_epoch": {int(e): r4(m) for e, m in zip(v.epoch, v.val_miou)},
            "train_loss_first_last": [r4(df.loss.iloc[0]), r4(df.loss.iloc[-1])]}


def error_panel(run_dir, sid, size=256):
    img = np.array(Image.open(ROOT / "data/dp800/images" / f"{sid}.png"))
    gt = np.array(Image.open(ROOT / "data/dp800/masks" / f"{sid}.png"))
    pr_rgb = np.array(Image.open(run_dir / "phase_maps/val" / f"{sid}.png").convert("RGB"))
    pr = np.all(pr_rgb == PALETTE[1], -1).astype(np.uint8)
    ign = gt == 255
    gt_rgb = PALETTE[np.where(ign, 0, gt)]; gt_rgb[ign] = 255
    err = np.full(gt.shape + (3,), 235, np.uint8)
    err[(gt == 0) & (pr == 1)] = (230, 60, 50); err[(gt == 1) & (pr == 0)] = (40, 110, 230); err[ign] = 255
    tiles = [np.stack([img] * 3, -1), gt_rgb, pr_rgb, err]
    row = np.concatenate([np.array(Image.fromarray(t).resize((size, size), Image.NEAREST)) for t in tiles], 1)
    buf = io.BytesIO(); Image.fromarray(row).save(buf, "PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- agent
class Agent:
    def __init__(self, a, out: Path, state=None):
        self.a, self.out = a, out
        self.client = anthropic.Anthropic()
        self.exp_dir = out / "exps"; self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.s = state or dict(messages=[], experiments=[], gpu_s=0.0, llm_s=0.0, cost=0.0, turns=0,
                               nudges=0, tokens=dict(input=0, output=0, cache_write=0, cache_read=0),
                               started=time.time(), finished=None, budget_warned=False, args=vars(a))

    # -------- bookkeeping
    def save(self):
        (self.out / "state.json").write_text(json.dumps(self.s, indent=1, default=str), encoding="utf-8")

    def log(self, fname, rec):
        with open(self.out / fname, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def run_dir(self, run_id):
        return B0_DIR if run_id == "B0" else self.exp_dir / run_id

    def budget(self):
        return dict(experiments_used=len(self.s["experiments"]), experiments_max=self.a.max_experiments,
                    gpu_min_used=round(self.s["gpu_s"] / 60, 1), gpu_min_max=self.a.gpu_budget_min,
                    llm_usd_used=round(self.s["cost"], 2), llm_usd_max=self.a.max_llm_usd)

    # -------- tools
    def t_get_history(self, _):
        b0 = json.loads((B0_DIR / "results.json").read_text())
        rows = [dict(run_id="B0", status="done", config_changes={}, val=compact_metrics(b0["val"]),
                     best_epoch=b0.get("best_epoch"), train_min=round(b0.get("train_time_s", 0) / 60, 1))]
        for e in self.s["experiments"]:
            rows.append({k: e.get(k) for k in ("run_id", "status", "hypothesis", "config_changes", "val",
                                                "best_epoch", "train_min", "sec_per_epoch", "error")})
        return {"runs": rows, "budget": self.budget()}

    def t_run_experiment(self, inp):
        b = self.budget()
        if b["experiments_used"] >= b["experiments_max"]:
            raise RuntimeError("experiment budget exhausted; call finish")
        remaining = self.a.gpu_budget_min * 60 - self.s["gpu_s"]
        if remaining < 60:
            raise RuntimeError("GPU budget exhausted; call finish")
        overrides = inp["config_overrides"]
        try:
            cfg = validate_config(overrides)
        except ValueError as e:
            raise RuntimeError(f"invalid config (no GPU time used): {e}")
        slug = re.sub(r"[^a-zA-Z0-9_]+", "_", inp["name"])[:40].strip("_") or "exp"
        run_id = f"E{len(self.s['experiments']) + 1:02d}_{slug}"
        rd = self.exp_dir / run_id; rd.mkdir(parents=True, exist_ok=True)
        (rd / "overrides.json").write_text(json.dumps(overrides, indent=1))
        rel = rd.relative_to(ROOT).as_posix()
        print(f"\n>>> {run_id}: {inp['hypothesis'][:200]}\n    overrides={overrides}", flush=True)
        t0 = time.time(); status, err = "done", None
        with open(rd / "train.log", "w", encoding="utf-8") as lf:
            try:
                p = subprocess.run([PY, "-u", "train.py", "--config", str(rd / "overrides.json"), "--out", rel],
                                   cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, timeout=remaining)
                if p.returncode != 0:
                    status = "failed"
            except subprocess.TimeoutExpired:
                status = "timeout"
        if status == "timeout" and (rd / "best.pt").exists():  # salvage best checkpoint so far
            subprocess.run([PY, "train.py", "--eval-only", "--out", rel], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            status = "timeout_partial"
        used = time.time() - t0
        self.s["gpu_s"] += used
        rec = dict(run_id=run_id, name=inp["name"], hypothesis=inp["hypothesis"], evidence=inp["evidence"],
                   overrides=overrides, config_changes=config_diff(cfg), status=status,
                   train_min=round(used / 60, 1), started=datetime.fromtimestamp(t0).isoformat())
        res_f = rd / "results.json"
        if res_f.exists() and "val" in json.loads(res_f.read_text()):
            r = json.loads(res_f.read_text())
            rec.update(val=compact_metrics(r["val"]), best_epoch=r.get("best_epoch"),
                       sec_per_epoch=r.get("sec_per_epoch") and round(r["sec_per_epoch"], 1),
                       peak_gpu_mem_gb=r.get("peak_gpu_mem_gb") and round(r["peak_gpu_mem_gb"], 2))
        else:
            tail = (rd / "train.log").read_text(encoding="utf-8", errors="ignore").splitlines()[-15:]
            tail = [l for l in tail if "warn" not in l.lower()]
            hint = " CUDA out of memory: reduce batch_size/crop or use a smaller encoder." \
                if any("out of memory" in l for l in tail) else ""
            rec["error"] = (status + hint + " | " + " / ".join(tail))[-1500:]
            if status != "timeout":
                rec["status"] = "failed"
        self.s["experiments"].append(rec)
        self.log("experiments.jsonl", rec)
        out = {k: rec.get(k) for k in ("run_id", "status", "val", "best_epoch", "train_min", "sec_per_epoch",
                                        "peak_gpu_mem_gb", "error")}
        if "val" in rec:
            out["curve"] = curve(rd)
            out["per_image_val"] = per_image_table(rd)
        out["budget"] = self.budget()
        print(f"<<< {run_id}: {status} val={rec.get('val')} ({rec['train_min']} min)", flush=True)
        return out

    def t_inspect_run(self, inp):
        rd = self.run_dir(inp["run_id"])
        if not (rd / "results.json").exists():
            raise RuntimeError(f"no results for run {inp['run_id']}")
        cfg = json.loads((rd / "config.json").read_text())
        res = json.loads((rd / "results.json").read_text())
        return {"run_id": inp["run_id"], "config": cfg, "val": compact_metrics(res["val"]),
                "best_epoch": res.get("best_epoch"), **curve(rd), "per_image_val": per_image_table(rd)}

    def t_view_errors(self, inp):
        rd = self.run_dir(inp["run_id"])
        if not (rd / "phase_maps/val").exists():
            raise RuntimeError(f"no validation phase maps for run {inp['run_id']}")
        df = pd.read_csv(rd / "per_image_val.csv")
        ids = inp.get("image_ids") or df.sort_values("miou").id.head(3).tolist()
        ids = [i for i in ids if i in set(df.id)][:4]
        if not ids:
            raise RuntimeError(f"unknown image ids; valid: {df.id.tolist()}")
        blocks = [{"type": "text", "text": "Each picture: SEM | ground truth (purple ferrite, teal martensite) | "
                                            "prediction | errors (red false martensite, blue missed)."}]
        for sid in ids:
            r = df.set_index("id").loc[sid]
            blocks.append({"type": "text", "text": f"{sid}: mIoU {r.miou:.3f}, martensite GT "
                                                    f"{r.gt_martensite_frac:.3f} pred {r.pred_martensite_frac:.3f}"})
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                       "data": error_panel(rd, sid)}})
        return blocks

    def t_search_literature(self, inp):
        res = literature.search(inp["query"], inp.get("max_results", 6))
        self.log("literature.jsonl", {"query": inp["query"], "source": res.get("source"),
                                      "titles": [p["title"] for p in res["papers"]]})
        return res

    def t_finish(self, inp):
        sel = inp["selected_run_id"]
        ok = sel == "B0" or any(e["run_id"] == sel and "val" in e for e in self.s["experiments"])
        if not ok:
            raise RuntimeError(f"{sel} is not a completed run")
        self.s["finished"] = dict(selected_run_id=sel, summary=inp["summary"], by="agent")
        return {"ok": True}

    # -------- LLM loop
    def call_llm(self):
        kw = dict(model=self.a.model, max_tokens=64000, system=SYSTEM, tools=TOOLS,
                  messages=self.s["messages"], thinking={"type": "adaptive"},
                  output_config={"effort": self.a.effort}, cache_control={"type": "ephemeral"})
        t0 = time.time()
        if self.a.fallback:
            with self.client.beta.messages.stream(**kw, betas=["server-side-fallback-2026-07-01"],
                                                  fallbacks="default") as st:
                msg = st.get_final_message()
        else:
            with self.client.messages.stream(**kw) as st:
                msg = st.get_final_message()
        dt = time.time() - t0
        u = msg.usage
        tok = dict(input=u.input_tokens or 0, output=u.output_tokens or 0,
                   cache_write=getattr(u, "cache_creation_input_tokens", 0) or 0,
                   cache_read=getattr(u, "cache_read_input_tokens", 0) or 0)
        p = PRICES.get(msg.model, PRICES.get(self.a.model))
        cost = (tok["input"] * p[0] + tok["output"] * p[1] + tok["cache_write"] * p[2]
                + tok["cache_read"] * p[3]) / 1e6
        fallback_used = any(getattr(it, "type", "") == "fallback_message" for it in (getattr(u, "iterations", None) or []))
        for k in tok:
            self.s["tokens"][k] += tok[k]
        self.s["cost"] += cost; self.s["llm_s"] += dt; self.s["turns"] += 1
        self.log("llm_calls.jsonl", dict(turn=self.s["turns"], t=datetime.now().isoformat(),
                                         requested=self.a.model, served=msg.model, stop=msg.stop_reason,
                                         latency_s=round(dt, 1), cost_usd=round(cost, 4), fallback=fallback_used,
                                         request_id=getattr(msg, "_request_id", None), **tok))
        return msg

    def dispatch(self, block):
        fn = getattr(self, f"t_{block['name']}", None)
        try:
            if fn is None:
                raise RuntimeError(f"unknown tool {block['name']}")
            if not isinstance(block.get("input"), dict):
                raise RuntimeError("tool input was not a JSON object")
            req = next(t for t in TOOLS if t["name"] == block["name"])["input_schema"].get("required", [])
            missing = [k for k in req if k not in block["input"]]
            if missing:
                raise RuntimeError(f"missing required fields: {missing}")
            out = fn(block["input"])
            content = out if isinstance(out, list) else json.dumps(out, default=str)
            return {"type": "tool_result", "tool_use_id": block["id"], "content": content}
        except Exception as e:
            return {"type": "tool_result", "tool_use_id": block["id"], "content": f"Error: {e}", "is_error": True}

    def kickoff(self):
        b0 = json.loads((B0_DIR / "results.json").read_text())
        msg = ("Here is the baseline B0 (U-Net++ / ResNet34, default config, 150 epochs).\n"
               f"Validation metrics (with TTA): {json.dumps(compact_metrics(b0['val']))}\n"
               f"Best epoch {b0.get('best_epoch')}, {b0.get('sec_per_epoch', 0):.1f} s/epoch, "
               f"peak GPU memory {b0.get('peak_gpu_mem_gb', 0):.2f} GB.\n"
               f"Validation curve: {json.dumps(curve(B0_DIR)['val_miou_by_epoch'])}\n"
               f"Per-image validation: {json.dumps(per_image_table(B0_DIR))}\n"
               f"Budget: {json.dumps(self.budget())}\n"
               "Improve on B0. Begin.")
        self.s["messages"].append({"role": "user", "content": msg})

    def run(self):
        if not self.s["messages"]:
            self.kickoff()
        while not self.s["finished"] and self.s["turns"] < self.a.max_turns:
            if self.s["cost"] >= self.a.max_llm_usd and self.s["budget_warned"]:
                print("LLM budget exhausted; stopping.", flush=True); break
            msg = self.call_llm()
            content = [b.model_dump(mode="json", exclude_none=True) for b in msg.content]
            for b in content:
                if b["type"] == "text" and b.get("text"):
                    print(f"\n[agent] {b['text']}", flush=True)
            if msg.stop_reason in ("refusal", "max_tokens"):
                self.log("events.jsonl", dict(event=msg.stop_reason, turn=self.s["turns"],
                                              details=str(getattr(msg, "stop_details", None))))
                print(f"stopped: {msg.stop_reason}", flush=True); self.save(); break
            self.s["messages"].append({"role": "assistant", "content": content})
            uses = [b for b in content if b["type"] == "tool_use"]
            if not uses:
                if self.s["nudges"] >= 3:
                    break
                self.s["nudges"] += 1
                self.s["messages"].append({"role": "user", "content":
                                           "Continue the study with your tools, or call finish if you are done."})
                self.save(); continue
            results = [self.dispatch(b) for b in uses]
            if self.s["cost"] >= self.a.max_llm_usd and not self.s["budget_warned"]:
                self.s["budget_warned"] = True
                results.append({"type": "text", "text": "LLM budget exhausted: call finish now."})
            self.s["messages"].append({"role": "user", "content": results})
            self.save()
        if not self.s["finished"]:  # agent did not finish: select best validation run automatically
            done = [e for e in self.s["experiments"] if "val" in e]
            b0 = json.loads((B0_DIR / "results.json").read_text())["val"]["miou"]
            best = max(done, key=lambda e: e["val"]["miou"], default=None)
            sel = best["run_id"] if best and best["val"]["miou"] > b0 else "B0"
            self.s["finished"] = dict(selected_run_id=sel, summary="(agent did not call finish)", by="harness")
        self.save()
        self.report()

    # -------- final evaluation + report
    def report(self):
        sel = self.s["finished"]["selected_run_id"]
        rd = self.run_dir(sel)
        res = json.loads((rd / "results.json").read_text())
        if "test" not in res:
            subprocess.run([PY, "train.py", "--eval-only", "--test", "--out", rd.relative_to(ROOT).as_posix()],
                           cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            res = json.loads((rd / "results.json").read_text())
        b0 = json.loads((B0_DIR / "results.json").read_text())
        wall = (self.s.get("ended") or time.time()) - self.s["started"]
        self.s["ended"] = self.s.get("ended") or time.time()
        rep = dict(
            condition="B2_single_llm", model=self.a.model, effort=self.a.effort, fallback_enabled=self.a.fallback,
            models_served=sorted({json.loads(l)["served"] for l in open(self.out / "llm_calls.jsonl")}),
            selected_run_id=sel, selected_by=self.s["finished"]["by"], agent_summary=self.s["finished"]["summary"],
            selected_config_changes=config_diff(json.loads((rd / "config.json").read_text())),
            val=compact_metrics(res["val"]), test=compact_metrics(res["test"]),
            b0_val=compact_metrics(b0["val"]), b0_test=compact_metrics(b0["test"]),
            n_experiments=len(self.s["experiments"]),
            n_failed=sum(e["status"] == "failed" for e in self.s["experiments"]),
            wall_time_min=round(wall / 60, 1), gpu_time_min=round(self.s["gpu_s"] / 60, 1),
            llm_time_min=round(self.s["llm_s"] / 60, 1), llm_calls=self.s["turns"],
            tokens=self.s["tokens"], llm_cost_usd_est=round(self.s["cost"], 3),
            human_interventions=self.a.human_interventions,
            experiments=[{k: e.get(k) for k in ("run_id", "status", "config_changes", "val", "train_min")}
                         for e in self.s["experiments"]])
        (self.out / "final_report.json").write_text(json.dumps(rep, indent=1, default=str))
        self.save()
        print("\n==== B2 final report ====")
        print(json.dumps({k: rep[k] for k in ("selected_run_id", "val", "test", "b0_test", "n_experiments",
                                              "gpu_time_min", "llm_time_min", "llm_cost_usd_est", "tokens")},
                         indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", default=None, help="existing agent_runs/<name> directory")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--no-fallback", dest="fallback", action="store_false",
                    help="disable server-side refusal fallback (strict single-model condition)")
    ap.add_argument("--max-experiments", type=int, default=12)
    ap.add_argument("--gpu-budget-min", type=float, default=360)
    ap.add_argument("--max-llm-usd", type=float, default=25)
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--human-interventions", type=int, default=0,
                    help="record of manual interventions during the run (for the effort comparison)")
    a = ap.parse_args()
    if not (B0_DIR / "results.json").exists():
        sys.exit("runs/B0/results.json missing: train B0 first (python train.py --config "
                 "configs/b0_unetpp_r34.json --out runs/B0 --test)")
    if a.resume:
        out = ROOT / a.resume
        state = json.loads((out / "state.json").read_text(encoding="utf-8"))
        agent = Agent(a, out, state)
    else:
        out = ROOT / "agent_runs" / (a.name or f"b2_{datetime.now():%Y%m%d_%H%M}")
        if (out / "state.json").exists():
            sys.exit(f"{out} exists; use --resume")
        out.mkdir(parents=True, exist_ok=True)
        agent = Agent(a, out)
    agent.run()


if __name__ == "__main__":
    main()
