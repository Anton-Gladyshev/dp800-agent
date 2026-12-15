"""Generate results.csv, architecture_trials.csv, progress.png and report.md from the ledger."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from seg import ledger
from seg import config as C
from scripts.selection import BASELINE, improved, latest_test, selected, trial


def architecture_trials(records, default_arch="Unet"):
    """Keep every human trial visible, even when it fails or misses the selection margin."""
    base = trial(records, BASELINE)
    baseline_arch = base.get("architecture") or base.get("meta", {}).get("architecture", default_arch)
    candidates = [r for r in records if r["kind"] == "trial" and r["arm"] == "B1"]
    rows = []
    for r in [base, *candidates]:
        meta = r.get("meta", {})
        changes = meta.get("changes", {})
        arch = r.get("architecture") or meta.get("architecture") or changes.get("model.arch", baseline_arch)
        other = {k: v for k, v in changes.items() if k != "model.arch"}
        if r is base:
            settings = "Baseline"
        elif "changes" not in meta:
            settings = "Unrecorded"
        else:
            settings = ", ".join(f"{k}={json.dumps(v)}" for k, v in sorted(other.items())) or "None"
        ok = r["status"] == "ok"
        if ok and r["data_signature"] != base["data_signature"]:
            raise ValueError(f"{r['tag']} cannot be compared to B0 across different data splits")
        rows.append({
            "arm": r["arm"], "tag": r["tag"], "architecture": arch, "status": r["status"],
            "other_changes_vs_b0": settings,
            "val_miou_mean": r["val_miou_mean"] if ok else "",
            "val_miou_std": r["val_miou_std"] if ok else "",
            "delta_vs_b0": r["val_miou_mean"] - base["val_miou_mean"] if ok else "",
            "val_iou_martensite": r.get("val_iou_per_class", {}).get("1", "") if ok else "",
            "val_frac_mae_pp": r["val_frac_mae_mean"] if ok else "",
            "wall_seconds": r.get("wall_seconds"), "parameters": r.get("parameters"),
            "peak_gpu_mib": r.get("peak_gpu_mib"), "error": r.get("error", ""),
        })
    return rows


def architecture_cells(r):
    names = {"Unet": "U-Net", "UnetPlusPlus": "U-Net++", "AttentionUnet": "Attention U-Net"}
    def number(key, fmt):
        return format(r[key], fmt) if r[key] not in ("", None) else ""
    score = f"{r['val_miou_mean']:.4f} ± {r['val_miou_std']:.4f}" if r["status"] == "ok" else r["status"]
    return [f"{r['arm']}/{r['tag']}", names.get(r["architecture"], r["architecture"]),
            r["other_changes_vs_b0"], score, number("delta_vs_b0", "+.4f"),
            number("val_iou_martensite", ".4f"), number("val_frac_mae_pp", ".2f"),
            number("wall_seconds", ".2f"), number("parameters", ",d"), number("peak_gpu_mib", ",.1f")]


def collect(runs, records):
    base = trial(records, BASELINE)
    arms = sorted({r["arm"] for r in records if r.get("kind") in {"trial", "iteration", "test_eval", "llm"}})
    rows = []
    for arm in arms:
        def events(kind):
            return [r for r in records if r.get("arm") == arm and r["kind"] == kind]
        source = selected(runs, arm)
        chosen = trial(records, source)
        if chosen["data_signature"] != base["data_signature"]:
            raise ValueError(f"{arm} uses different labels or partitions from B0")
        test = latest_test(records, arm, source)
        tr, calls, effort = events("trial"), events("llm"), events("effort")
        its = events("iteration")
        # A corrected proposal or resubmitted step counts as another call for the same task.
        unique_steps = {(r.get("iter"), r.get("step", "").removesuffix("_fix").split("#retry")[0]) for r in calls}
        def total(key):
            return sum(r.get(key, 0) or 0 for r in calls)
        def pm(record, key):
            return f"{record[key + '_mean']:.4f} ± {record[key + '_std']:.4f}"
        delta = chosen["val_miou_mean"] - base["val_miou_mean"]
        row = {
            "arm": arm, "source_arm": source[0], "best_tag": source[1],
            "val_miou": pm(chosen, "val_miou"), "delta_val": f"{delta:+.4f}",
            "val_frac_mae_pp": f"{chosen['val_frac_mae_mean']:.2f}",
            "test_miou": pm(test, "test_miou") if test else "",
            "test_frac_mae_pp": f"{test['test_frac_mae_pp']:.2f}" if test else "",
            "test_frac_bias_pp": f"{test['test_frac_bias_pp']:+.2f}" if test else "",
            "trials": len(tr), "failed": sum(r["status"] != "ok" for r in tr),
            "accepted": sum(bool(r.get("accepted")) for r in its) if its else "",
            "compute_hours": f"{sum(r.get('wall_seconds', 0) for r in tr) / 3600:.5f}",
            "test_seconds": f"{sum(t['wall_seconds'] for t in events('test_eval')):.1f}" if test else "",
            "test_attempts": len(events("test_start")),
            "llm_calls": len(calls), "llm_retries": len(calls) - len(unique_steps),
            "models": ", ".join(sorted({r.get("model", "") for r in calls})),
            "retrievals": sum(len(r.get("retrievals", [])) for r in calls),
            "llm_cost_usd": f"{total('cost_usd'):.3f}",
            "llm_tokens_in_out": f"{total('input_tokens') + total('cache_read_tokens') + total('cache_write_tokens')}/{total('output_tokens')}",
            "llm_minutes": f"{total('seconds') / 60:.2f}",
            "researcher_minutes": f"{sum(r['minutes'] for r in effort):.1f}" if effort else "",
            "interventions": len(effort) if effort else "",
        }
        for metric in ("iou", "precision", "recall"):
            for key, phase in (("0", "ferrite"), ("1", "martensite")):
                row[f"test_{metric}_{phase}"] = f"{test['test_' + metric + '_per_class'][key]:.4f}" if test else ""
        rows.append(row)
    return rows


def progress(records, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    base = trial(records, BASELINE)
    start = base["val_miou_mean"]
    for row in rows:
        arm = row["arm"]
        if arm == "B0":
            continue
        xs, ys, cs = [0], [start], [0.]
        cost = 0.
        for r in records:
            if r.get("arm") != arm:
                continue
            if r["kind"] == "llm":
                cost += r.get("cost_usd", 0) or 0
            elif arm == "B1" and r["kind"] == "trial":
                xs.append(xs[-1] + 1)
                take = r["status"] == "ok" and improved(r["val_miou_mean"], ys[-1], base)
                ys.append(r["val_miou_mean"] if take else ys[-1])
                cs.append(cost)
            elif r["kind"] == "iteration":
                xs.append(r["iter"])
                ys.append(r["val_miou_mean"] if r.get("accepted") else ys[-1])
                cs.append(cost)
        axes[0].step(xs, ys, where="post", label=arm, marker="o", ms=3)
        if any(cs):
            axes[1].step(cs, ys, where="post", label=arm, marker="o", ms=3)
    axes[0].set(xlabel="Trial (B1) or agent iteration", ylabel="Selected validation mIoU")
    axes[1].set(xlabel="Cumulative LLM cost (USD)", ylabel="Selected validation mIoU")
    for ax in axes:
        ax.axhline(start, ls="--", color="#6e7581", label="B0")
        ax.grid(alpha=.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "progress.png", dpi=150)
    plt.close(fig)


def markdown(rows, records, smoke=False, architectures=None):
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", r"\|").replace("\n", " ") if c != "" else "—" for c in cells) + " |"
    def table(headers, body):
        return [line(headers), line(["---"] * len(headers)), *(line(row) for row in body), ""]
    title = "Synthetic smoke test for the DP800 workflow" if smoke else "DP800 phase segmentation"
    md = [f"# {title}", "",
          "Scores show the mean and sample standard deviation over seeds. Δ is relative to B0. "
          "Martensite area errors are in percentage points. A dash indicates missing or inapplicable data.", ""]
    md += table(["Arm", "Selected model", "Validation mIoU", "Δ", "Validation MAE", "Test mIoU", "Test MAE", "Test bias"],
                ([r["arm"], f"{r['source_arm']}/{r['best_tag']}", r["val_miou"], r["delta_val"], r["val_frac_mae_pp"],
                  r["test_miou"], r["test_frac_mae_pp"], r["test_frac_bias_pp"]] for r in rows))
    if architectures is None:
        architectures = architecture_trials(records, "TinySmoke" if smoke else "Unet")
    md += ["## Architecture comparison on validation images", "",
           "Every B1 trial appears here, including candidates that fell below the selection threshold. "
           "When other settings change, the score reflects their combined effect with the architecture. "
           "Time covers all seeds. [Download trial data](architecture_trials.csv)", ""]
    md += table(["Trial", "Architecture", "Other changes vs B0", "mIoU", "Δ vs B0", "Martensite IoU",
                 "Area MAE (pp)", "Time (s)", "Trainable parameters", "Peak GPU (MiB)"],
                (architecture_cells(r) for r in architectures))
    md += ["## Test performance by phase", ""]
    md += table(["Arm", "Phase", "IoU", "Precision", "Recall"],
                ([r["arm"], phase, *(r[f"test_{metric}_{phase}"] for metric in ("iou", "precision", "recall"))]
                 for r in rows for phase in ("ferrite", "martensite")))
    md += ["## Research effort", "", "Training hours cover all recorded trials, including failures. "
           "Shared baseline costs appear once under B0. Interventions count manual effort entries.", ""]
    md += table(["Arm", "Trials", "Failed", "Accepted", "Training h", "Test s", "Human min", "Interventions"],
                ([r[k] for k in ("arm", "trials", "failed", "accepted", "compute_hours", "test_seconds",
                                "researcher_minutes", "interventions")] for r in rows))
    md += table(["Arm", "Models", "LLM calls", "Retries", "Retrievals", "Tokens in/out", "LLM min", "LLM USD"],
                ([r[k] for k in ("arm", "models", "llm_calls", "llm_retries", "retrievals", "llm_tokens_in_out", "llm_minutes", "llm_cost_usd")]
                 for r in rows))
    md += ["![Validation progress and LLM cost](progress.png)", "", "## Experimental decisions", ""]
    prov = []
    base = trial(records, BASELINE)
    human = base["val_miou_mean"]
    for r in records:
        if r["kind"] == "iteration":
            citations = [f"{c.get('id', '')} {c.get('title', '')} {c.get('doi_or_url') or ''}".strip()
                         for c in r.get("evidence") or []]
            delta = r.get("delta")
            status = r.get("status", "rejected")
            outcome = "accepted" if r.get("accepted") else ("rejected" if status == "ok" else status)
            prov.append([r["arm"], r["iter"], json.dumps(r.get("changes")), " · ".join(citations),
                         r.get("hypothesis") or r.get("error") or "", f"{delta:+.4f}" if delta is not None else "",
                         outcome])
        elif r["kind"] == "trial" and r["arm"] == "B1":
            meta = r.get("meta", {})
            delta, outcome = "", r["status"]
            if outcome == "ok":
                score = r["val_miou_mean"]
                delta = f"{score - human:+.4f}"
                if improved(score, human, base):
                    human, outcome = score, "accepted"
                else:
                    outcome = "rejected"
            prov.append(["B1", r["tag"], json.dumps(meta.get("changes")), "", meta.get("note", ""), delta, outcome])
    md += table(["Arm", "Step", "Changes", "Paper and DOI or URL", "Rationale", "Δ vs prior model", "Outcome"], prov)
    scope = "This synthetic test checks software only." if smoke else "The benchmark covers one DP800 dataset."
    md += ["## Interpretation", "", scope + " Seed variation describes repeated training "
           "on the same fields. Small differences may reflect validation selection or training noise. "
           "When several settings changed together, the measured effect applies to that combination.", ""]
    forced = [f"{r['arm']} at {r['time']}" for r in records if r["kind"] == "test_start" and r.get("forced")]
    if forced:
        md += ["Explicit test access overrides were recorded for " + ", ".join(forced) + ".", ""]
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    records = ledger.read(a.runs)
    rows = collect(a.runs, records)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = C.load(Path(a.runs).joinpath(*BASELINE, "config.yaml"))
    architectures = architecture_trials(records, cfg["model"]["arch"])
    for filename, data in [("results.csv", rows), ("architecture_trials.csv", architectures)]:
        with (out / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    progress(records, rows, out)
    text = markdown(rows, records, smoke=cfg["model"]["arch"] == "TinySmoke" or cfg["data"].get("synthetic", False),
                    architectures=architectures)
    (out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
