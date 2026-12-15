"""Research controller. No GPU or raw images needed with --stage or --runner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from seg import config as C, ledger
from seg.execution import add_runner, baseline, check_result, request_identity, require_open, submit, write_json

from . import prompts, resources as resource_step, schema
from .evidence import citation_errors
from .llm import ClaudeCLI, MockLLM


def spent(a):
    return sum(r.get("cost_usd", 0) for r in ledger.read(a["runs"])
               if r["kind"] == "llm" and r["arm"] == a["arm"])


def call(llm, a, it, step, prompt, shape):
    """Stop when a step fails. Never substitute unverified literature or retry unknown bills."""
    lit = step in ("literature", "resources")  # both use Valency and are verified the same way
    remaining = a["max_total_usd"] - spent(a)
    if remaining <= 0:
        raise SystemExit(f"{a['arm']} reached the estimated LLM budget. No new call made.")
    model = a["models"].get(step.split('_')[0]) or a["models"]["literature"]
    r = llm.run(prompt, model, system=prompts.SYSTEM, schema=shape, use_literature_tools=lit,
                max_turns=a.get("literature_max_turns", 20) if lit else None,
                max_budget_usd=min(remaining, a["max_budget_usd_per_call"]))
    keys = ("model", "cost_usd", "input_tokens", "output_tokens", "cache_read_tokens",
            "cache_write_tokens", "seconds", "num_turns", "error", "tools_used", "denied_tools", "retrievals")
    ledger.append(a["runs"], dict(kind="llm", arm=a["arm"], iter=it, step=step,
                  **{k: getattr(r, k) for k in keys}))
    if r.error or not isinstance(r.data, dict):
        raise SystemExit(f"{step} stopped: {r.error or 'missing JSON'}. Check account and cost before --resume.")
    if lit:
        if not r.retrievals or not r.verified_cards:
            raise SystemExit("Missing Valency evidence. Fix the connection before --resume.")
        if a["backend"] != "mock" and any(c.get("mock") for c in r.verified_cards):
            raise SystemExit("Mock cards are forbidden in real runs.")
    return r


def propose(llm, a, it, cfg, best, history, tried, arm_dir):
    lit = a["literature"]
    part = {k: v for k, v in C.trainable_part(cfg).items() if k not in ("budget", "seeds")}
    # Exactly the same diagnosis and context with and without literature.
    d = call(llm, a, it, "diagnose", prompts.diagnose(part, best, history), prompts.DIAGNOSE_SCHEMA).data
    hyps, queries = d.get("hypotheses"), d.get("queries")
    if not isinstance(hyps, list) or not isinstance(queries, list) or not queries:
        raise SystemExit("Invalid diagnosis. No training started.")
    cards = []
    if lit:
        r = call(llm, a, it, "literature", prompts.literature(queries, hyps), prompts.LIT_SCHEMA)
        cards = r.verified_cards
        with (arm_dir / "evidence.jsonl").open("a") as f:
            for card in cards:
                f.write(json.dumps(dict(iter=it, queries=queries, **card)) + "\n")

    found = None
    if lit and a.get("resources"):
        try:
            found = resource_step.step(call, llm, a, it, queries, hyps, arm_dir)
        except SystemExit as e:  # a failed data search must not stop the research loop
            print(f"Resource step skipped: {e}")
            store = arm_dir / "resources.json"
            found = json.loads(store.read_text()) if store.exists() else []

    space = schema.describe()
    if not a.get("allow_pretrained_changes", False):
        space = "\n".join(line for line in space.splitlines() if not line.startswith("- model.encoder_weights:"))
    prompt = prompts.propose(part, best, history, cards, space, schema.MAX_CHANGES, lit, hypotheses=hyps,
                             resources=found)
    citable = cards + [{"id": r["id"]} for r in (found or []) if r.get("fetched")]
    for step in ("propose", "propose_fix"):
        p = call(llm, a, it, step, prompt, prompts.PROPOSE_SCHEMA).data
        changes, ids = p.get("changes"), p.get("evidence_ids")
        errors = schema.validate(changes) + citation_errors(ids, citable, lit)
        if lit and isinstance(ids, list) and not set(ids) & {c["id"] for c in cards}:
            errors.append("cite at least one literature card as well")
        if not errors and str(changes.get("model.encoder_weights", "")).endswith("micronet"):
            micronet = {r["id"] for r in (found or []) if r.get("fetched") and r.get("weights")}
            if not micronet & set(ids):
                errors.append("MicroNet weights need a cited, fetched MicroNet resource")
        if not all(isinstance(p.get(k), str) and p[k].strip() for k in ("hypothesis", "expected_effect")):
            errors.append("include hypothesis and expected_effect")
        if not errors and "model.encoder_weights" in changes and not a.get("allow_pretrained_changes", False):
            errors.append("pretrained weights are fixed in this run")
        if not errors:
            cand = C.with_changes(cfg, changes)["model"]
            if cand["arch"] in ("AttentionUnet", "UnetPlusPlus") and cand["encoder"] != "resnet34":
                errors.append("Use resnet34 with AttentionUnet and UnetPlusPlus in this experiment")
        if not errors and C.fingerprint(C.with_changes(cfg, changes)) in tried:
            errors.append("configuration already tried")
        if not errors:
            break
        prompt += f"\nRejected: {json.dumps(changes)}. Reasons: {errors}. Propose again."
    rec = dict(iter=it, changes=changes if isinstance(changes, dict) else {},
               evidence_ids=ids if not errors else [], hypothesis=str(p.get("hypothesis", "")),
               expected_effect=str(p.get("expected_effect", "")), hypotheses=hyps, queries=queries,
               evidence=[c for c in cards if not errors and c["id"] in ids],
               resources=[r["id"] for r in (found or []) if not errors and r["id"] in ids],
               mock=a["backend"] == "mock", accepted=False)
    if errors:
        rec.update(status="invalid_proposal", error="; ".join(errors))
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-config", required=True)
    parser.add_argument("--fetch-runner", help="executable that downloads resources on the worker (overrides YAML)")
    add_runner(parser)
    args = parser.parse_args()
    a = C.load(args.agent_config)
    if args.fetch_runner:
        a["fetch_runner"] = args.fetch_runner
    arm, runs = a["arm"], a["runs"]
    require_open(runs)
    if arm not in ("B2", "B3", "B2-noLit") or a.get("literature") is not (arm != "B2-noLit"):
        parser.error("Use B2/B3 with literature or B2-noLit without it.")
    if a["backend"] not in ("mock", "claude_cli"):
        parser.error("Unknown backend")
    cfg0 = C.load(a["base_config"])
    if (cfg0["model"]["arch"] == "TinySmoke") != (a["backend"] == "mock"):
        parser.error("Use the mock backend only with TinySmoke and vice versa.")
    a["accept_margin"] = cfg0.get("selection", {}).get("accept_margin", 0.003)
    start = baseline(cfg0, runs)
    arm_dir = Path(runs) / arm
    state, pending = arm_dir / "state.json", arm_dir / "pending.json"
    if state.exists() and not args.resume:
        parser.error(f"{arm} already exists. Use --resume or new runs.")
    arm_dir.mkdir(parents=True, exist_ok=True)
    # Bind the run to the scientific protocol. Connection and spend controls may be edited on resume.
    protocol = {k: a.get(k) for k in ("backend", "models", "literature", "accept_margin", "allow_pretrained_changes",
                                      "resources")}
    protocol.update(baseline=start["fingerprint"], data_signature=start["data_signature"])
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

    def snapshot():
        write_json(state, dict(best_tag=tag, protocol=protocol, iterations=len(history)))
        (arm_dir / "history.jsonl").write_text("".join(json.dumps(h) + "\n" for h in history))

    snapshot()
    best_cfg = C.load(arm_dir / tag / "config.yaml")
    best = json.loads((arm_dir / tag / "summary.json").read_text())
    check_result(best, request_identity(best_cfg, "B0" if tag == "it00" else arm,
                                        "baseline" if tag == "it00" else tag))
    tried = {start["fingerprint"]} | {h["fingerprint"] for h in history if "fingerprint" in h}
    llm = MockLLM() if a["backend"] == "mock" else ClaudeCLI(
        a.get("cli", "claude"), a.get("literature_tools"), a["max_budget_usd_per_call"])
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
                print(f"{arm}: STOP file found, ending after {len(history)} iterations")
                break
            if spent(a) >= a["max_total_usd"]:
                print("Estimated LLM budget exhausted")
                break
            if a["backend"] == "mock":
                llm.i = it - 1
            rec = propose(llm, a, it, best_cfg, best, history, tried, arm_dir)
            rec["parent"] = tag
            write_json(pending, rec)
        if rec.get("status") != "invalid_proposal":
            new_cfg = C.with_changes(best_cfg, rec["changes"])
            trial_tag = f"it{it:02d}"
            s = submit(new_cfg, arm, trial_tag, runs, {k: rec[k] for k in
                       ("changes", "hypothesis", "evidence_ids", "expected_effect", "mock")}, args)
            if s is None:
                return
            tried.add(s["fingerprint"])
            rec.update({k: s.get(k) for k in ("tag", "fingerprint", "status", "error", "val_miou_mean",
                                                "val_miou_std", "val_frac_mae_mean")})
            if s["status"] == "ok":
                rec["delta"] = s["val_miou_mean"] - best["val_miou_mean"]
                rec["accepted"] = rec["delta"] > a["accept_margin"]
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
