"""LLM backends with cost accounting.

ClaudeCLI runs Claude Code headless (`claude -p`). Its advantage here: the Valency plugin's OAuth
sign-in lives in Claude Code, so the literature step gets Valency tools with no extra auth code.
Steps that must not use tools run with built-in tools off and no MCP servers.

MockLLM returns canned JSON for offline smoke tests.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

from scripts.configure import CONTROLLER, read_profile, validate_model_url

from . import evidence, structured

NO_MATCHING_PAPER = "No card title and paper identifier matched the Valency responses."


@dataclass
class LLMResult:
    data: dict | None
    text: str
    model: str
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    seconds: float = 0.0
    num_turns: int = 0
    tools_used: list[str] = field(default_factory=list)
    error: str | None = None
    denied_tools: list[str] = field(default_factory=list)
    verified_cards: list[dict] = field(default_factory=list)
    retrievals: list[dict] = field(default_factory=list)
    repairs: int = 0


def _extract_json(text: str, schema: dict | None = None) -> dict | None:
    return structured.extract(text, schema)


def _resolve_endpoint(endpoint: dict | None) -> dict:
    """Resolve once before any CLI calls. Only an absent endpoint selects the default backend."""
    if endpoint is None:
        return {}
    if not isinstance(endpoint, dict):
        raise ValueError("model_endpoint must be a mapping.")
    source = "model_endpoint.base_url"
    value = endpoint.get("base_url")
    if "base_url_env" in endpoint:
        source = endpoint["base_url_env"]
        if not isinstance(source, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", source):
            raise ValueError("model_endpoint.base_url_env must name an environment variable.")
        value = os.environ.get(source)
        if source == "DP800_MODEL_URL" and value is None:
            try:
                value = read_profile(CONTROLLER).get(source)
            except FileNotFoundError:
                pass
    if not validate_model_url(value):
        raise ValueError(f"Set {source} to a valid HTTP(S) model server URL without credentials, query or fragment.")
    return {**endpoint, "base_url": value}


class ClaudeCLI:
    def __init__(self, cli: str = "claude", literature_tools: list[str] | None = None,
                 max_budget_usd_per_call: float | None = None, timeout_s: int = 900,
                 endpoint: dict | None = None, repairs: int | None = None):
        """endpoint: optional self-hosted Anthropic-compatible model server, e.g.
        {"base_url_env": "DP800_MODEL_URL", "token": "none", "free": true}.
        Claude Code then talks to that server, keeps the Valency MCP tools, and records no spend."""
        self.cli = cli
        self.endpoint = _resolve_endpoint(endpoint)
        self.literature_tools = ["mcp__plugin_valency_valency"] if literature_tools is None else literature_tools
        self.max_budget = max_budget_usd_per_call
        self.timeout = timeout_s
        # Schema repair retries for tool-free steps. A self-hosted model gets more (it costs nothing and does
        # not enforce --json-schema); a billed model rarely needs one.
        self.repairs = (2 if self.endpoint.get("free") else 1) if repairs is None else repairs

    def run(self, prompt: str, model: str, system: str | None = None, schema: dict | None = None,
            use_literature_tools: bool = False, max_turns: int | None = None,
            max_budget_usd: float | None = None, images: list[str] | None = None) -> LLMResult:
        """One call; for tool-free steps with a schema, validate the reply and send concrete errors back."""
        r = self._once(prompt, model, system, schema, use_literature_tools, max_turns, max_budget_usd, images)
        if use_literature_tools or not schema:
            return r
        total = r
        for attempt in range(self.repairs):
            errors = structured.conform(r.data, schema)[1] if isinstance(r.data, dict) else ["no JSON object found"]
            if r.data is not None and not errors:
                break
            if r.error and r.error != "No JSON object in reply.":
                break  # CLI or budget failure: never retry an unknown bill
            left = None if max_budget_usd is None else max_budget_usd - total.cost_usd
            if left is not None and left <= 0:
                break
            r = self._once(structured.repair_prompt(prompt, r.text, errors, schema), model, system, schema,
                           False, max_turns, left, images)
            for k in ("cost_usd", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
                      "seconds", "num_turns"):
                setattr(r, k, getattr(r, k) + getattr(total, k))
            r.repairs = attempt + 1
            total = r
        if isinstance(total.data, dict):
            # Remaining schema problems are left to the caller's own checks (e.g. an invalid proposal is
            # recorded as such) rather than ending the run.
            total.data = structured.conform(total.data, schema)[0]
        return total

    def _once(self, prompt, model, system, schema, use_literature_tools, max_turns, max_budget_usd,
              images) -> LLMResult:

        free = bool(self.endpoint.get("free"))
        limits = [] if free else [n for n in (max_budget_usd, self.max_budget) if n is not None]
        if any(n <= 0 or not math.isfinite(n) for n in limits):
            return LLMResult(None, "", model, error="No valid call budget remaining.")
        # Stream events expose tool_use + tool_result. A final result alone is
        # insufficient to prove that papers came from a live tool invocation.
        # Feed long evidence and history via stdin to avoid the Windows command-line size limit.
        cmd = [self.cli, "-p", "--model", model, "--no-session-persistence", "--tools", ""]
        if system:
            cmd += ["--system-prompt", system]
        if schema:
            cmd += ["--json-schema", json.dumps(schema)]
        allowed = []
        if use_literature_tools:
            try:
                allowed = evidence.tool_names(self.literature_tools)
            except ValueError as ex:
                return LLMResult(None, "", model, error=str(ex))
            cmd += ["--output-format", "stream-json", "--verbose", "--allowedTools", *allowed,
                    "--permission-mode", "dontAsk"]
        else:
            cmd += ["--output-format", "json", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}']
            if images:
                # Figure reading: the only tool is Read, limited to the copied images in the temporary folder.
                cmd[cmd.index("--tools") + 1] = "Read"
                cmd += ["--allowedTools", "Read(./*.png)", "--permission-mode", "dontAsk"]
                max_turns = max_turns or len(images) + 4
        if max_turns:
            cmd += ["--max-turns", str(max_turns)]
        if limits:
            cmd += ["--max-budget-usd", str(min(limits))]
        env = None
        if self.endpoint.get("base_url"):
            env = dict(os.environ, ANTHROPIC_BASE_URL=self.endpoint["base_url"],
                       ANTHROPIC_AUTH_TOKEN=os.environ.get(self.endpoint.get("token_env", ""), self.endpoint.get("token", "none")),
                       CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
            env.pop("ANTHROPIC_API_KEY", None)
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory() as cwd:
            if images:  # also allow the absolute path of the copies
                cmd[cmd.index("Read(./*.png)") + 1:cmd.index("Read(./*.png)") + 1] = [f"Read(/{cwd}/*.png)"]
            for i, img in enumerate(images or []):
                with open(img, "rb") as src, open(os.path.join(cwd, f"figure{i + 1}.png"), "wb") as dst:
                    dst.write(src.read())
            try:
                p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                                   timeout=self.timeout, cwd=cwd, env=env)
            except subprocess.TimeoutExpired:
                return LLMResult(None, "", model, seconds=time.monotonic() - t0,
                                 error="Claude CLI timed out; spend unknown.")
            except OSError:
                return LLMResult(None, "", model, seconds=time.monotonic() - t0,
                                 error="Cannot start Claude CLI. Check executable and permissions.")
        dt = time.monotonic() - t0
        # Do not log stdout, stderr, tool payloads or permission inputs, including on failure.
        try:
            if use_literature_tools:
                events = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
                if not all(isinstance(e, dict) for e in events):
                    raise ValueError
                index = next(i for i, e in enumerate(events) if e.get("type") == "result")
                out, events = events[index], events[:index]
            else:
                events, out = [], json.loads(p.stdout)
            if not isinstance(out, dict):
                raise ValueError
        except (ValueError, StopIteration, AttributeError):
            return LLMResult(None, "", model, seconds=dt,
                             error=f"Claude CLI exit {p.returncode}, no valid result. Check version and sign-in.")
        u = out.get("usage") or {}
        text = out.get("result") if isinstance(out.get("result"), str) else ""
        data = out.get("structured_output") if isinstance(out.get("structured_output"), dict) else _extract_json(text, schema)
        result = LLMResult(
            data=data if isinstance(data, dict) else None, text="" if use_literature_tools else text,
            # Claude Code prices unknown models with Anthropic rates; a self-hosted server costs nothing.
            model=model, cost_usd=0.0 if free else float(out.get("total_cost_usd") or 0.0),
            input_tokens=int(u.get("input_tokens") or 0), output_tokens=int(u.get("output_tokens") or 0),
            cache_read_tokens=int(u.get("cache_read_input_tokens") or 0),
            cache_write_tokens=int(u.get("cache_creation_input_tokens") or 0),
            seconds=dt, num_turns=int(out.get("num_turns") or 0),
            denied_tools=[d["tool_name"] for d in out.get("permission_denials") or []
                          if isinstance(d, dict) and isinstance(d.get("tool_name"), str)],
        )
        if p.returncode or out.get("is_error") or out.get("subtype", "success") != "success":
            result.error = f"Claude CLI failed (exit {p.returncode}, {out.get('subtype', 'unknown')})."
            result.data = None
        elif result.data is None:
            result.error = "No JSON object in reply."
        if use_literature_tools:
            result.verified_cards, result.retrievals = evidence.verify(
                events, (result.data or {}).get("cards", []), allowed)
            result.tools_used = [r["tool"] for r in result.retrievals]
            if not result.error and not result.retrievals:
                result.error = "No successful Valency paper tool call. Check server name and authorization."
            elif not result.error and not result.verified_cards:
                result.error = NO_MATCHING_PAPER
            result.data = {"cards": result.verified_cards} if not result.error else None
        return result


class MockLLM:
    """Deterministic stand-in: cycles through plausible proposals. For smoke tests only."""

    PROPOSALS = [
        {"changes": {"loss.name": "ce_dice", "loss.dice_weight": 0.5},
         "hypothesis": "boundary errors dominate; overlap-based loss should sharpen phase boundaries",
         "evidence_ids": ["E1"], "target_metric": "miou", "expected_effect": "+0.01 mIoU"},
        {"changes": {"aug.gamma": 0.2, "aug.brightness_contrast": 0.2},
         "hypothesis": "etching contrast varies between images", "evidence_ids": ["E2"],
         "target_metric": "fraction_mae_pp", "expected_effect": "lower fraction error on dark images"},
        {"changes": {"infer.tta": "flip"}, "hypothesis": "cheap TTA smooths predictions",
         "evidence_ids": ["E3"], "target_metric": "miou", "expected_effect": "+0.005 mIoU"},
    ]

    def __init__(self):
        self.i = 0

    def run(self, prompt, model, system=None, schema=None, use_literature_tools=False, max_turns=None,
            max_budget_usd=None, images=None):
        if max_budget_usd is not None and max_budget_usd <= 0:
            return LLMResult(None, "", f"mock:{model}", error="No valid call budget remaining.")
        cards, retrievals = [], []
        if use_literature_tools:
            data = {"cards": [
                {"id": "E1", "title": "(mock) Boundary-aware losses for microstructure segmentation", "year": 2024,
                 "doi_or_url": "mock", "finding": "Dice/Lovasz terms improve thin-phase IoU",
                 "suggested_change": "loss.name=ce_dice"},
                {"id": "E2", "title": "(mock) Contrast augmentation for SEM", "year": 2023, "doi_or_url": "mock",
                 "finding": "gamma jitter improves robustness to etching variation",
                 "suggested_change": "aug.gamma=0.2"},
                {"id": "E3", "title": "(mock) Test-time image flips", "year": 2024, "doi_or_url": "mock",
                 "finding": "flip averaging stabilizes predictions", "suggested_change": "infer.tta=flip"}]}
            cards = data["cards"]
            for card in cards:
                card.update(source_id="mock:" + card["id"], tool="mock", tool_use_id="mock", mock=True)
            retrievals = [{"mock": True, "tool": "mock", "tool_use_id": "mock",
                           "matched_source_ids": [c["source_id"] for c in cards]}]
        elif schema and "queries" in json.dumps(schema):
            data = {"hypotheses": ["errors concentrate at ferrite/martensite boundaries"],
                    "queries": ["dual-phase steel SEM martensite segmentation deep learning",
                                "boundary loss thin phase segmentation microscopy"]}
        else:
            data = dict(self.PROPOSALS[self.i % len(self.PROPOSALS)])
            lit_arm = "no literature access" not in prompt
            if not lit_arm:
                data["evidence_ids"] = []
            src = data["evidence_ids"][0] if lit_arm else "assumption"
            data["provenance"] = {k: {"source": src, "detail": "mock"} for k in data["changes"]}
            self.i += 1
        return LLMResult(data, json.dumps(data), f"mock:{model}", cost_usd=0.0, input_tokens=len(prompt) // 4,
                         output_tokens=60, seconds=0.01, num_turns=1,
                         verified_cards=cards, retrievals=retrievals)
