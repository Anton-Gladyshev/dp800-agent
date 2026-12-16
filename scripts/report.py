"""Report selections, cost, validation trajectories and evidence-linked experiments from the ledger."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from seg import ledger
from seg import config as C
from scripts import report_heading
from scripts.attribution import describe as describe_attribution
from scripts.selection import BASELINE, human_decision, latest_test, selected, trial


def rate(value):
    return "" if value is None else f"{value:.4f}"


def gpu_seconds(record):
    # One GPU per worker. Never call CPU time or an unknown device "GPU hours".
    return (record.get("wall_seconds") or 0.) if str(record.get("device", "")).startswith("cuda") else 0.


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
            "val_small_island_recall": rate(r.get("val_small_island_recall")),
            "val_boundary_error": rate(r.get("val_boundary_error")),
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
        setup = [e for e in effort if e.get("phase") == "setup"]
        effort = [e for e in effort if e.get("phase", "research") == "research"]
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
            "val_small_island_recall": rate(chosen.get("val_small_island_recall")),
            "val_boundary_error": rate(chosen.get("val_boundary_error")),
            "test_small_island_recall": rate((test or {}).get("test_small_island_recall")),
            "test_boundary_error": rate((test or {}).get("test_boundary_error")),
            "test_miou": pm(test, "test_miou") if test else "",
            "test_frac_mae_pp": f"{test['test_frac_mae_pp']:.2f}" if test else "",
            "test_frac_bias_pp": f"{test['test_frac_bias_pp']:+.2f}" if test else "",
            "trials": len(tr), "failed": sum(r["status"] != "ok" for r in tr),
            "accepted": sum(bool(r.get("accepted")) for r in its) if its else "",
            "compute_hours": f"{sum(r.get('wall_seconds', 0) for r in tr) / 3600:.5f}",
            "gpu_hours": f"{sum(gpu_seconds(r) for r in tr) / 3600:.5f}" if any(gpu_seconds(r) for r in tr) else "",
            "test_seconds": f"{sum(t['wall_seconds'] for t in events('test_eval')):.1f}" if test else "",
            "test_attempts": len(events("test_start")),
            "llm_calls": len(calls), "llm_retries": len(calls) - len(unique_steps),
            "models": ", ".join(sorted({r.get("model", "") for r in calls})),
            "retrievals": sum(len(r.get("retrievals", [])) for r in calls),
            "llm_cost_usd": f"{total('cost_usd'):.3f}",
            "llm_tokens_in_out": f"{total('input_tokens') + total('cache_read_tokens') + total('cache_write_tokens')}/{total('output_tokens')}",
            "llm_minutes": f"{total('seconds') / 60:.2f}",
            "researcher_minutes": f"{sum(r['minutes'] for r in effort):.1f}" if effort else "",
            "setup_minutes": f"{sum(r['minutes'] for r in setup):.1f}" if setup else "",
            "weight_policy": next((i["weight_policy"] for i in its if "weight_policy" in i), ""),
            "minutes_saved_vs_b1": "",
            "interventions": len(effort) if effort else "",
        }
        for metric in ("iou", "precision", "recall"):
            for key, phase in (("0", "ferrite"), ("1", "martensite")):
                row[f"test_{metric}_{phase}"] = f"{test['test_' + metric + '_per_class'][key]:.4f}" if test else ""
        rows.append(row)
    human = next((r["researcher_minutes"] for r in rows if r["arm"] == "B1"), "")
    for row in rows:
        if human and row["researcher_minutes"] and row["arm"] in ("B2", "B3", "B2-noLit"):
            row["minutes_saved_vs_b1"] = f"{float(human) - float(row['researcher_minutes']):+.1f}"
    return rows


def progress(records, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    base = trial(records, BASELINE)
    start = base["val_miou_mean"]
    for row in rows:
        arm = row["arm"]
        if arm == "B0":
            continue
        xs, ys, cs, hours = [0], [start], [0.], [0.]
        cost = gpu = 0.
        incumbent = base
        for r in records:
            if r.get("arm") != arm:
                continue
            if r["kind"] == "llm":
                cost += r.get("cost_usd", 0) or 0
            elif r["kind"] == "trial":
                gpu += gpu_seconds(r) / 3600
                if arm == "B1":
                    xs.append(xs[-1] + 1)
                    if human_decision(r, incumbent, base)["accepted"]:
                        incumbent = r
                    ys.append(incumbent["val_miou_mean"])
                    cs.append(cost)
                    hours.append(gpu)
            elif r["kind"] == "iteration":
                xs.append(r["iter"])
                ys.append(r["val_miou_mean"] if r.get("accepted") else ys[-1])
                cs.append(cost)
                hours.append(gpu)
        color = {"B1": "#12776b", "B2": "#2c5fad", "B3": "#b14e23", "B2-noLit": "#774897"}.get(arm)
        for ax, values in zip(axes, [xs, hours, cs]):
            if any(values):
                ax.step(values, ys, where="post", label=arm, marker="o", ms=4, color=color)
    axes[0].set(xlabel="Trial (B1) or agent iteration", ylabel="Selected validation mIoU")
    axes[1].set(xlabel="GPU hours beyond B0")
    axes[2].set(xlabel="Cumulative LLM cost (USD)")
    for ax in axes:
        if not ax.lines:
            ax.text(.5, .76, "No observations yet", ha="center", transform=ax.transAxes, color="#526373")
        ax.axhline(start, ls="--", color="#6e7581", label="B0")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "progress.png", dpi=150)
    plt.close(fig)


def experiment_rows(records):
    """One row per decision, including trials that did not produce a usable checkpoint."""
    base = incumbent = trial(records, BASELINE)
    for r in records:
        if r["kind"] == "iteration":
            result, meta = r, r
            parent = r.get("parent")
        elif r["kind"] == "trial" and r["arm"] == "B1":
            parent = incumbent["tag"]
            result = human_decision(r, incumbent, base)
            meta = r.get("meta", {})
            if result["accepted"]:
                incumbent = r
        else:
            continue
        evidence = meta.get("evidence") or []
        decision = "accepted" if result.get("accepted") else ("rejected" if r.get("status") == "ok"
                                                              else r.get("status", "rejected"))
        def summarize(key):
            return " · ".join(f"{e['id']} {e[key]}" for e in evidence if e.get(key))
        yield {
            "arm": r["arm"], "step": r.get("iter", r.get("tag")), "parent": parent,
            "changes": json.dumps(meta.get("changes", {}), sort_keys=True),
            "hypothesis": meta.get("hypothesis") or meta.get("note", ""),
            "references": " · ".join(f"{c.get('id', '')} {c.get('title', '')} {c.get('doi_or_url') or ''}".strip()
                                     for c in evidence),
            "basis": summarize("basis"), "method": summarize("method"), "finding": summarize("finding"),
            "limitation": summarize("limitation"), "retrieval_sha256": summarize("result_sha256"),
            "resources": json.dumps(meta.get("cited_resources", [])), "resource_error": meta.get("resource_error"),
            "target": meta.get("target_metric", ""), "expected": meta.get("expected_effect", ""),
            **{f"delta_{k}": result.get("metric_deltas", {}).get(k, result.get("delta") if k == "miou" else None)
               for k in ("miou", "fraction_mae_pp", "small_island_recall", "boundary_error")},
            "observed": result.get("hypothesis_outcome", "") if r["kind"] == "iteration" else "",
            "decision": decision, "reason": r.get("error") or result.get("decision_reason", ""),
        }


def copy_panels(runs, out, rows):
    """Use only previously rendered predictions. Never invoke inference or open test data."""
    root = Path(runs)
    images = sorted((root / "B0/final_test").glob("seed_*/*_comparison.png"))
    if not images:
        return []
    chosen = images[0]
    panels = []
    for row in rows:
        arm = row["arm"]
        if not row["test_miou"] or (arm != "B0" and row["source_arm"] == "B0"):
            continue
        panel = root / arm / "final_test" / chosen.parent.name / chosen.name
        if panel.is_file():
            relative = Path("panels") / f"{arm}.png"
            (out / relative).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(panel, out / relative)
            panels.append(f"![{arm} · {chosen.parent.name} · {chosen.stem}]({relative.as_posix()})")
    return panels


def markdown(rows, records, smoke=False, architectures=None, panels=None):
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", r"\|").replace("\n", " ") if c != "" else "—" for c in cells) + " |"
    def table(headers, body):
        return [line(headers), line(["---"] * len(headers)), *(line(row) for row in body), ""]
    title = "Synthetic smoke test for the DP800 workflow" if smoke else "DP800 phase segmentation"
    md = [report_heading(title), "",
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
    md += ["## Small regions and boundaries", "",
           "Recall counts martensite islands up to 200 native pixels with more than half their area recovered. "
           "Boundary error measures the misclassified fraction in a band around phase interfaces.", ""]
    md += table(["Arm", "Val island recall", "Val boundary error", "Test island recall", "Test boundary error"],
                ([r[k] for k in ("arm", "val_small_island_recall", "val_boundary_error",
                                 "test_small_island_recall", "test_boundary_error")] for r in rows))
    if panels:
        md += ["## Matched field from the frozen evaluation", "",
               "The first saved field and seed are shown for each distinct selection. Arms reusing B0 share its panel.",
               "", *panels, ""]
    md += ["## Research effort", "", "Training hours include failures. GPU hours count recorded single-GPU runtime. "
           "The shared baseline appears once. Savings compare logged research minutes with B1, excluding setup. "
           "Missing logs stay blank. Negative savings mean more time was spent.", ""]
    md += table(["Arm", "Trials", "Failed", "Accepted", "Training h", "GPU h", "Test s", "Setup min", "Research min",
                 "Min saved vs B1", "Interventions"],
                ([r[k] for k in ("arm", "trials", "failed", "accepted", "compute_hours", "gpu_hours", "test_seconds",
                                "setup_minutes", "researcher_minutes", "minutes_saved_vs_b1", "interventions")] for r in rows))
    md += table(["Arm", "Models", "LLM calls", "Retries", "Retrievals", "Tokens in/out", "LLM min", "LLM USD"],
                ([r[k] for k in ("arm", "models", "llm_calls", "llm_retries", "retrievals", "llm_tokens_in_out", "llm_minutes", "llm_cost_usd")]
                 for r in rows))
    md += ["![Validation progress, GPU hours and LLM cost](progress.png)", "", "## Experimental decisions", ""]
    base = trial(records, BASELINE)
    rules = base.get("meta", {})
    md += [f"Acceptance requires a validation mIoU gain above {rules.get('accept_margin', .003):g} over the incumbent."]
    if rules.get("max_frac_mae_increase_pp") is not None:
        md += [f"Fraction MAE may rise at most {rules['max_frac_mae_increase_pp']:g} pp relative to both B0 and the incumbent."]
    if any(row["weight_policy"] == "discovery" for row in rows):
        md += ["**Exploratory run.** Newly discovered weights were eligible. Literature access and weight access may both affect results."]
    md += [""]
    experiments = list(experiment_rows(records))
    if experiments:
        md += ["[Download decisions, citations, measured effects and evidence hashes](experiments.csv)", "",
               "B1 configuration edits are relative to B0. Agent edits and all score differences use the prior selection. "
               "A better target metric can still miss the acceptance criteria. "
               "The reading level and interpretation of each paper are reported by the model.", ""]
        def signed(number):
            return f"{number:+.4f}" if number is not None else ""
        md += table(["Trial", "Change", "Paper and DOI or URL", "Reading level", "Hypothesis", "Predicted effect"],
                    ([f"{x['arm']}/{x['step']}", x["changes"], x["references"], x["basis"], x["hypothesis"],
                      x["expected"]] for x in experiments))
        md += table(["Trial", "Target", "Observed direction", "Δ mIoU", "Δ MAE (pp)", "Δ island recall",
                     "Δ boundary error", "Decision", "Reason"],
                    ([f"{x['arm']}/{x['step']}", x["target"], x["observed"], signed(x["delta_miou"]),
                      signed(x["delta_fraction_mae_pp"]), signed(x["delta_small_island_recall"]),
                      signed(x["delta_boundary_error"]), x["decision"], x["reason"]] for x in experiments))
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
    for filename, data in [("results.csv", rows), ("architecture_trials.csv", architectures),
                           ("experiments.csv", list(experiment_rows(records)))]:
        if not data:
            continue
        with (out / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    progress(records, rows, out)
    text = markdown(rows, records, smoke=cfg["model"]["arch"] == "TinySmoke" or cfg["data"].get("synthetic", False),
                    architectures=architectures, panels=copy_panels(a.runs, out, rows))
    histories = {arm: [r for r in records if r["kind"] == "iteration" and r["arm"] == arm]
                 for arm in ("B2", "B3", "B2-noLit")}
    for arm in ("B2", "B3"):
        if histories[arm]:
            name = f"attribution_{arm}.md"
            detail = describe_attribution(arm, "B2-noLit", histories[arm], histories["B2-noLit"])
            (out / name).write_text(detail, encoding="utf-8")
            text += f"\n[Valency attribution for {arm} versus B2-noLit]({name})\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
