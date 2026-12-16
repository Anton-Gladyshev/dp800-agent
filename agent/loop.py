"""Research controller. No GPU or raw images needed with --stage or --runner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from seg import config as C, ledger
from seg.decision import TARGETS, assess, metrics, selection_rules
from seg.execution import (add_runner, baseline, check_result, request_identity, require_dispatch,
                           require_open, submit, write_json)

from . import figures, fulltext, prompts, provenance, structured, protocol as research, resources as resource_step, schema
from .evidence import citation_errors
from .llm import NO_MATCHING_PAPER, ClaudeCLI, MockLLM


class CallFailed(SystemExit):
    """A model call failed or exhausted its allowance. Further spending requires review."""


def spent(a):
    return sum(r.get("cost_usd", 0) for r in ledger.read(a["runs"])
               if r["kind"] == "llm" and r["arm"] == a["arm"])


def synth_route(llm, a, it, arm_dir: Path, questions=None) -> list[dict]:
    """Valency route finding: which paper's method best simulates DP800-like micrographs, and with what parameters.

    Refreshed every `synth_route_every` iterations. The verified cards get IDs S1, S2, ... and are stored in
    synth_route.json / synth_route.jsonl and in the ledger (kind=synth_route). A proposal that sets the
    `synthetic` key must cite at least one of them."""
    path = arm_dir / "synth_route.json"
    old = json.loads(path.read_text()) if path.exists() else None
    if old and it - old["iter"] < int(a.get("synth_route_every", 5)) and not questions:
        return old["cards"]
    try:
        r = call(llm, a, it, "synth_route", prompts.synth_route(a.get("synthetic_reference", {}), questions),
                 prompts.LIT_SCHEMA)
    except CallFailed as e:
        # Only spend limits stop the run. A failed or unmatched route search keeps the previous cards (or none:
        # then this round cannot propose synthetic data) and is retried at the next iteration.
        if "budget" in str(e):
            raise
        print(f"Synthesis route not refreshed: {e}")
        return old["cards"] if old else []
    cards = [dict(c, id=f"S{i + 1}", route=True) for i, c in enumerate(r.verified_cards)]
    if a.get("figure_extract") and a["backend"] != "mock":
        # Martensite fraction, island/grain size, morphology read from the papers' micrographs (agent/figures.py).
        cards = figures.enrich(call, llm, a, it, cards, fatal=(CallFailed,))
    write_json(path, {"iter": it, "cards": cards})
    with (arm_dir / "synth_route.jsonl").open("a") as f:
        f.write(json.dumps({"iter": it, "cards": cards}) + "\n")
    ledger.append(a["runs"], {"kind": "synth_route", "arm": a["arm"], "iter": it, "questions": questions or [],
                              "cards": [{k: c.get(k) for k in ("id", "title", "doi_or_url", "method", "suggested_change",
                                                               "figure_status", "figure_data") if k in c}
                                        for c in cards]})
    return cards


def call(llm, a, it, step, prompt, shape, images=None):
    """Stop when a step fails. Never substitute unverified literature or retry unknown bills."""
    lit = step in ("literature", "resources", "synth_route")  # all use Valency and are verified the same way
    remaining = a["max_total_usd"] - spent(a)
    if remaining <= 0:
        raise CallFailed(f"{a['arm']} reached the estimated LLM budget. No new call made.")
    model = (a.get("figure_model") if step == "figures" else None) or a["models"].get(step.split('_')[0]) \
        or a["models"]["literature"]
    r = llm.run(prompt, model, system=prompts.SYSTEM, schema=shape, use_literature_tools=lit,
                max_turns=a.get("literature_max_turns", 20) if lit else None,
                max_budget_usd=min(remaining, a["max_budget_usd_per_call"]), **({"images": images} if images else {}))
    keys = ("model", "cost_usd", "input_tokens", "output_tokens", "cache_read_tokens",
            "cache_write_tokens", "seconds", "num_turns", "error", "tools_used", "denied_tools", "retrievals",
            "repairs")
    ledger.append(a["runs"], dict(kind="llm", arm=a["arm"], iter=it, step=step,
                  **{k: getattr(r, k, 0) for k in keys}))
    if r.error or not isinstance(r.data, dict):
        if step == "resources" and r.retrievals and r.error == NO_MATCHING_PAPER:
            raise ValueError("No matching resource papers in this iteration")
        raise CallFailed(f"{step} stopped: {r.error or 'missing JSON'}. Check account and cost before --resume.")
    if lit:
        if not r.retrievals or not r.verified_cards:
            raise CallFailed("Missing Valency evidence. Fix the connection before --resume.")
        if a["backend"] != "mock" and any(c.get("mock") for c in r.verified_cards):
            raise CallFailed("Mock cards are forbidden in real runs.")
    return r


def propose(llm, a, it, cfg, best, history, tried, arm_dir):
    lit = a["literature"]
    part = {k: v for k, v in C.trainable_part(cfg).items() if k not in ("budget", "seeds", "weight_inventory")}
    # Exactly the same diagnosis and context with and without literature.
    d = call(llm, a, it, "diagnose", prompts.diagnose(part, best, history), prompts.DIAGNOSE_SCHEMA).data
    hyps, queries = d.get("hypotheses"), d.get("queries")
    if not isinstance(hyps, list) or not isinstance(queries, list) or not queries:
        raise SystemExit("Invalid diagnosis. No training started.")
    # Questions the previous proposal could not answer from its cards go to Valency in this iteration.
    oq_path = arm_dir / "open_questions.json"
    asked = [q for q in (json.loads(oq_path.read_text()).get("questions", []) if oq_path.exists() else [])
             if isinstance(q, str) and q.strip()][:2] if lit else []
    if asked and not a.get("data_only"):
        queries = asked + [q for q in queries if q not in asked]
    cards = []
    if lit and not a.get("data_only"):
        # Slower self-hosted models may need fewer queries per call to finish within the turn limit.
        lit_queries = queries[: int(a["literature_max_queries"])] if a.get("literature_max_queries") else queries
        r = call(llm, a, it, "literature", prompts.literature(lit_queries, hyps), prompts.LIT_SCHEMA)
        # Reserve R<number> for resources, distinct from all literature citations.
        cards = [c for c in r.verified_cards if not (c["id"].startswith("R") and c["id"][1:].isdigit())]
        if not cards:
            raise SystemExit("No usable paper IDs. Use E1, E2, ... for Valency papers.")
        if a.get("fulltext") and a["backend"] != "mock":
            # Concrete settings with page and quote from the open-access text of the verified papers.
            cards = fulltext.enrich(call, llm, a, it, cards, fatal=(CallFailed,))
        with (arm_dir / "evidence.jsonl").open("a") as f:
            for card in cards:
                f.write(json.dumps(dict(iter=it, queries=queries, **card)) + "\n")

    if lit and a.get("allow_synthetic"):
        cards = cards + synth_route(llm, a, it, arm_dir, asked if a.get("data_only") else None)

    found, resource_error = None, None
    if lit and a.get("resources"):
        try:
            found = resource_step.step(call, llm, a, it, queries, hyps, arm_dir)
        except CallFailed:
            raise
        except (SystemExit, OSError, ValueError) as e:
            resource_error = str(e)[:500]
            print(f"Resource step skipped: {resource_error}")
            found = []  # never approve a new checkpoint using a stale fetch log

    options = research.weight_options(cfg, a, found)
    allow_extra = bool(a.get("allow_external_data"))
    datasets = {r["id"]: r for r in (found or []) if r.get("fetched") and r.get("open")
                and not r.get("weights") and r.get("inventory")} if allow_extra else {}
    allow_synth = bool(a.get("allow_synthetic"))
    data_only = bool(a.get("data_only"))
    space = research.action_space(schema.describe(extra=allow_extra, synthetic=allow_synth, data_only=data_only),
                                  a, options)
    prompt = prompts.propose(part, best, history, cards, space, schema.MAX_CHANGES, lit, hypotheses=hyps,
                             resources=found, datasets=datasets if allow_extra else None,
                             synthetic=a.get("synthetic_reference", {}) if allow_synth else None)
    citable = cards + [{"id": r["id"]} for r in (found or []) if r.get("fetched")]
    for step in ("propose", "propose_fix"):
        p = call(llm, a, it, step, prompt, prompts.PROPOSE_SCHEMA).data
        changes, ids = structured.coerce_values(p.get("changes")), p.get("evidence_ids")
        errors = (schema.validate(changes, extra=allow_extra, synthetic=allow_synth, data_only=data_only)
                  + citation_errors(ids, citable, lit))
        if lit and not errors and not set(ids) & {c["id"] for c in cards}:
            errors.append("cite at least one literature card as well")
        if not errors and isinstance(changes, dict):
            errors += provenance.errors(changes, p.get("provenance"), {c["id"] for c in citable}, lit)
        if (not errors and isinstance(changes, dict) and changes.get("synthetic")
                and not set(ids) & {c["id"] for c in cards if c.get("route")}):
            errors.append("a synthetic generator must cite a synthesis-route card (S1, S2, ...)")
        target = p.get("target_metric")
        if not isinstance(target, str) or target not in TARGETS or metrics(best)[target] is None:
            errors.append("choose a measured target_metric from " + ", ".join(TARGETS))
        if not all(isinstance(p.get(k), str) and p[k].strip() for k in ("hypothesis", "expected_effect")):
            errors.append("include hypothesis and expected_effect")
        if not errors:
            try:
                cand = research.candidate(cfg, changes, ids, a, options, datasets)
                if C.fingerprint(cand) in tried:
                    errors.append("configuration already tried")
            except ValueError as e:
                errors.append(str(e))
        if not errors:
            break
        prompt += f"\nRejected: {json.dumps(changes)}. Reasons: {errors}. Propose again."
    rec = dict(iter=it, changes=changes if isinstance(changes, dict) else {},
               evidence_ids=ids if not errors else [], hypothesis=str(p.get("hypothesis", "")),
               target_metric=target if isinstance(target, str) else None,
               expected_effect=str(p.get("expected_effect", "")), hypotheses=hyps, queries=queries,
               weight_policy=a.get("weight_policy", "fixed"), resource_error=resource_error,
               resource_count=len(found or []), hypothesis_outcome="untested",
               evidence=[c for c in cards if not errors and c["id"] in ids],
               resources=[r["id"] for r in (found or []) if not errors and r["id"] in ids],
               cited_resources=[{k: r.get(k) for k in ("id", "url", "valency_paper", "weight_sha256", "license")}
                                for r in (found or []) if not errors and r["id"] in ids],
               mock=a["backend"] == "mock", accepted=False,
               provenance=provenance._expand(provenance.normalise(p.get("provenance")), provenance.keys(changes))
               if not errors else {},
               valency_share=provenance.share(changes, p.get("provenance"), {c["id"] for c in cards}
                                              | {r["id"] for r in (found or [])}) if not errors else None,
               asked_questions=asked,
               open_questions=[q for q in (p.get("open_questions") or []) if isinstance(q, str)][:2] if lit else [])
    if lit:
        write_json(oq_path, {"iter": it, "questions": rec["open_questions"]})
    if errors:
        rec.update(status="invalid_proposal", error="; ".join(errors))
    else:
        if cand.get("weight_inventory") != cfg.get("weight_inventory"):
            rec["weight_inventory"] = cand["weight_inventory"]
        if "extra_data" in changes:
            rec["extra_data"] = cand.get("extra_data", [])
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-config", required=True)
    parser.add_argument("--fetch-runner", help="executable that downloads resources on the worker (overrides YAML)")
    add_runner(parser)
    args = parser.parse_args()
    a = C.load(args.agent_config)
    arm, runs = a["arm"], a["runs"]
    require_open(runs)
    if arm not in ("B2", "B3", "B2-noLit") or a.get("literature") is not (arm != "B2-noLit"):
        parser.error("Use B2/B3 with literature or B2-noLit without it.")
    if a["backend"] not in ("mock", "claude_cli"):
        parser.error("Unknown backend")
    cfg0 = C.load(a["base_config"])
    a["pinned_weights"] = cfg0.get("weight_inventory", {})
    if (cfg0["model"]["arch"] == "TinySmoke") != (a["backend"] == "mock"):
        parser.error("Use the mock backend only with TinySmoke and vice versa.")
    # Check connection settings before creating or modifying a run.
    try:
        llm = MockLLM() if a["backend"] == "mock" else ClaudeCLI(
            a.get("cli", "claude"), a.get("literature_tools"), a["max_budget_usd_per_call"],
            timeout_s=int(a.get("cli_timeout_s", 900)), endpoint=a.get("model_endpoint"))
    except ValueError as exc:
        parser.error(str(exc))
    rules = selection_rules(cfg0)
    start = baseline(cfg0, runs)
    require_dispatch(runs, args)
    arm_dir = Path(runs) / arm
    state, pending = arm_dir / "state.json", arm_dir / "pending.json"
    if state.exists() and not args.resume:
        parser.error(f"{arm} already exists. Use --resume or new runs.")
    arm_dir.mkdir(parents=True, exist_ok=True)
    # Bind the run to the scientific protocol. Connection and spend controls may be edited on resume.
    protocol = research.prepare(a, args, start)
    if state.exists() and json.loads(state.read_text()).get("protocol") != protocol:
        raise SystemExit("Protocol or data changed. Use a fresh run directory.")
    if not state.exists():
        C.save(cfg0, arm_dir / "it00/config.yaml")
        write_json(arm_dir / "it00/summary.json", start)
    # An iteration event commits the decision. Rebuild derived files after an interruption.
    history = [r for r in ledger.read(runs) if r["kind"] == "iteration" and r["arm"] == arm]
    if [r["iter"] for r in history] != list(range(1, len(history)+1)):
        raise SystemExit("Inconsistent iteration order in ledger.")
    tag = next((h["tag"] for h in reversed(history) if h["accepted"]), "it00")

    def snapshot(stop_reason=None):
        write_json(state, dict(best_tag=tag, protocol=protocol, iterations=len(history), stop_reason=stop_reason))
        (arm_dir / "history.jsonl").write_text("".join(json.dumps(h) + "\n" for h in history))

    snapshot()
    best_cfg = C.load(arm_dir / tag / "config.yaml")
    best = json.loads((arm_dir / tag / "summary.json").read_text())
    check_result(best, request_identity(best_cfg, "B0" if tag == "it00" else arm,
                                        "baseline" if tag == "it00" else tag))
    tried = {start["fingerprint"]} | {h["fingerprint"] for h in history if "fingerprint" in h}
    if pending.exists() and json.loads(pending.read_text())["iter"] <= len(history):
        pending.unlink()
    t0 = time.monotonic()
    for it in range(len(history)+1, a["iterations"]+1):
        if pending.exists():
            rec = json.loads(pending.read_text())
            if rec["iter"] != it or rec["parent"] != tag:
                raise SystemExit("Pending trial does not match history.")
        else:
            if (arm_dir / "STOP").exists():  # touch runs/<arm>/STOP to end a continuous run after this round
                snapshot(stop_reason="operator_stop")
                print(f"{arm}: STOP file found, ending after {len(history)} iterations")
                break
            if spent(a) >= a["max_total_usd"]:
                snapshot(stop_reason="budget_exhausted")
                print("Estimated LLM budget exhausted")
                break
            if a["backend"] == "mock":
                llm.i = it - 1
            rec = propose(llm, a, it, best_cfg, best, history, tried, arm_dir)
            rec["parent"] = tag
            write_json(pending, rec)
        if rec.get("status") != "invalid_proposal":
            new_cfg = C.with_changes(best_cfg, {k: v for k, v in rec["changes"].items() if k != "extra_data"})
            if "extra_data" in rec:  # resolved worker folders; [] removes external data
                new_cfg["extra_data"] = rec["extra_data"]
                if not rec["extra_data"]:
                    new_cfg.pop("extra_data")
            if "weight_inventory" in rec:
                new_cfg["weight_inventory"] = rec["weight_inventory"]
            trial_tag = f"it{it:02d}"
            s = submit(new_cfg, arm, trial_tag, runs, {k: rec[k] for k in
                       ("changes", "hypothesis", "evidence_ids", "expected_effect", "target_metric",
                        "weight_policy", "mock")}, args)
            if s is None:
                return
            tried.add(s["fingerprint"])
            rec.update({k: s.get(k) for k in ("tag", "fingerprint", "status", "error", "val_miou_mean",
                                                "val_miou_std", "val_frac_mae_mean")})
            rec.update(assess(s, best, start, rules, rec["target_metric"]))
            if rec["accepted"]:
                tag, best_cfg, best = trial_tag, new_cfg, s
        ledger.append(runs, {"kind": "iteration", "arm": arm, **rec})
        history.append(rec)
        snapshot()
        pending.unlink()
        print(f"[{arm} {it}] {rec['status']}: {rec['changes']} accepted={rec['accepted']} {rec.get('error') or ''}")
    summary = dict(arm=arm, best_tag=tag, best_val_miou=best["val_miou_mean"], iterations=len(history),
                   llm_cost_usd=spent(a), loop_seconds_this_session=time.monotonic()-t0)
    write_json(arm_dir / "agent_summary.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
