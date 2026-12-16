"""Structured LLM output: tolerant JSON extraction, schema coercion and validation, repair prompts.

Ideas adapted from the matextract book (https://matextract.pub, MIT licence), chapter on constrained decoding:
state the target schema, check every reply against it, and send concrete validation errors back to the model
instead of accepting or silently dropping a malformed reply. Claude Code enforces --json-schema itself; a
self-hosted model behind an Anthropic-compatible endpoint does not, so its replies go through this module.

Only lossless coercions are applied (null or a single string where a list of strings is expected, a number
written as a string, a JSON object written as a string). Anything else becomes a validation error.
"""
from __future__ import annotations

import ast
import json
import re

_ID_LIST = re.compile(r"^[A-Za-z]+\d+(\s*[,;\s]\s*[A-Za-z]+\d+)*$")


def _candidates(text: str):
    """JSON object candidates in order of preference: whole text, fenced blocks, balanced {...} spans."""
    yield text
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S):
        yield m.group(1)
    depth, start, in_str, esc = 0, None, False, False
    spans = []
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str, esc = True, False
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                spans.append(text[start:i + 1])
    yield from sorted(spans, key=len, reverse=True)
    a, b = text.find("{"), text.rfind("}")
    if a >= 0 and b > a:
        yield text[a:b + 1]


def _loads(s: str):
    try:
        return json.loads(s)
    except ValueError:
        pass
    fixed = re.sub(r",\s*([}\]])", r"\1", s)  # trailing commas
    try:
        return json.loads(fixed)
    except ValueError:
        pass
    try:  # Python literal: single quotes, True/False/None
        v = ast.literal_eval(fixed)
        return json.loads(json.dumps(v))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None


def extract(text: str, schema: dict | None = None) -> dict | None:
    """First JSON object in text; with a schema, the candidate with the fewest validation errors."""
    text = (text or "").strip()
    best, best_err = None, None
    for c in _candidates(text):
        v = _loads(c.strip())
        if not isinstance(v, dict):
            continue
        if schema is None:
            return v
        v, errors = conform(v, schema)
        if not errors:
            return v
        if best is None or len(errors) < best_err:
            best, best_err = v, len(errors)
    return best


def _types(schema: dict) -> list[str]:
    t = schema.get("type")
    return t if isinstance(t, list) else [t] if t else []


def _is(v, t: str) -> bool:
    return {"object": isinstance(v, dict), "array": isinstance(v, list), "string": isinstance(v, str),
            "integer": isinstance(v, int) and not isinstance(v, bool),
            "number": isinstance(v, (int, float)) and not isinstance(v, bool),
            "boolean": isinstance(v, bool), "null": v is None}.get(t, True)


def _coerce(v, schema: dict):
    types = _types(schema)
    if not types or any(_is(v, t) for t in types):
        return v
    if "array" in types:
        items = schema.get("items", {})
        if v is None or v == "":
            return []
        if isinstance(v, str) and "string" in _types(items):
            return [s for s in re.split(r"[,;\s]+", v.strip()) if s] if _ID_LIST.match(v.strip()) else [v]
    if isinstance(v, str):
        if "object" in types or "array" in types:
            p = _loads(v)
            if any(_is(p, t) for t in types):
                return p
        if "integer" in types and re.fullmatch(r"[+-]?\d+", v.strip()):
            return int(v)
        if "number" in types:
            try:
                return float(v)
            except ValueError:
                pass
        if "boolean" in types and v.strip().lower() in ("true", "false"):
            return v.strip().lower() == "true"
    if "string" in types and isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(v)
    return v


def conform(data, schema: dict, path: str = "$"):
    """(coerced data, list of errors) for the JSON-schema subset used here."""
    data = _coerce(data, schema)
    types = _types(schema)
    if types and not any(_is(data, t) for t in types):
        return data, [f"{path} must be {' or '.join(types)}, got {type(data).__name__}"]
    errors = []
    if "enum" in schema and data not in schema["enum"]:
        errors.append(f"{path} must be one of {schema['enum']}")
    if isinstance(data, dict):
        props = schema.get("properties", {})
        for k in schema.get("required", []):
            if k not in data:
                errors.append(f"{path}.{k} is required")
        out = {}
        for k, v in data.items():
            if k in props:
                out[k], e = conform(v, props[k], f"{path}.{k}")
                errors += e
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{k} is not allowed")
            else:
                out[k] = v
        data = out
    elif isinstance(data, list):
        if "minItems" in schema and len(data) < schema["minItems"]:
            errors.append(f"{path} needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(data) > schema["maxItems"]:
            data = data[: schema["maxItems"]]
        if "items" in schema:
            res = [conform(v, schema["items"], f"{path}[{i}]") for i, v in enumerate(data)]
            data = [r[0] for r in res]
            errors += [e for r in res for e in r[1]]
    return data, errors


def repair_prompt(prompt: str, reply: str, errors: list[str], schema: dict) -> str:
    return (f"{prompt}\n\nYour previous reply could not be used.\nProblems: {errors[:12]}\n"
            f"Previous reply (truncated):\n{(reply or '')[:3000]}\n\n"
            f"Reply again with ONE JSON object only, no prose and no code fence, matching this JSON schema:\n"
            f"{json.dumps(schema)}")


def coerce_values(changes):
    """Config values written as strings ("0.75", "true") become numbers or booleans. Other strings stay."""
    if not isinstance(changes, dict):
        return changes
    out = {}
    for k, v in changes.items():
        t = v.strip() if isinstance(v, str) else None
        if t is not None and re.fullmatch(r"[+-]?\d+", t):
            out[k] = int(t)
        elif t is not None and re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", t):
            out[k] = float(t)
        elif t is not None and t.lower() in ("true", "false"):
            out[k] = t.lower() == "true"
        else:
            out[k] = v
    return out
