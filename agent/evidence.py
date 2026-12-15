"""Audit Valency retrievals from Claude Code stream events without persisting payloads.

A match verifies that this paper's identifier and title were returned. It does
not verify an LLM's interpretation of the paper or imply full-text access.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from collections import Counter
from urllib.parse import unquote, urlsplit

# Only paper discovery and lookup. Never auto-approve a whole MCP server.
READ_TOOLS = (
    "semantic_search_papers", "search_by_abstract", "search_by_abstract_batch",
    "search_by_title", "get_paper_by_id", "get_paper_versions", "find_similar_papers",
    "get_citing_papers", "search_by_author", "search_by_category", "search_by_venue",
    "search_cross_category", "filter_papers_with_doi", "search_by_comments", "filter_by_license",
    "get_author_papers",
)


def tool_names(configured: list[str]) -> list[str]:
    """Expand a configured Claude MCP server prefix, or restrict to specific read tools."""
    names = []
    for value in configured:
        if not isinstance(value, str):
            raise ValueError("Valency tool names must be strings.")
        parts = value.strip().split("__")
        if (len(parts) not in (2, 3) or parts[0] != "mcp"
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", parts[1])):
            raise ValueError("Expected mcp__<Valency server> or an explicit Valency paper tool.")
        selected = READ_TOOLS if len(parts) == 2 or parts[2] == "*" else [parts[2]]
        for name in selected:
            if name not in READ_TOOLS:
                raise ValueError("Only supported Valency paper search and lookup tools are permitted.")
            names.append(f"mcp__{parts[1]}__{name}")
    if not names:
        raise ValueError("No Valency paper tools configured.")
    return sorted(set(names))


_DOI = re.compile(r"10\.\d{4,9}/[-._;()/:a-z0-9]+", re.I)
_ARXIV = re.compile(r"\d{4}\.\d{4,5}(?:v\d+)?", re.I)
_WORK = re.compile(r"W_[a-z0-9]+", re.I)
RESOURCE_URL = re.compile(
    r"https?://(?:www\.)?(?:github\.com/|zenodo\.org/|doi\.org/10\.5281/zenodo\.|figshare\.com/|"
    r"kaggle\.com/|materialsdata\.nist\.gov/|data\.mendeley\.com/|huggingface\.co/)"
    r"[^\s\\\"'<>)\]},;]+", re.I)
_TOKEN = re.compile(
    r"(?<![\w/])(?:https?://[^\s<>\"'\]\[]+|10\.\d{4,9}/[-._;()/:a-z0-9]+"
    r"|(?:arxiv:\s*)?\d{4}\.\d{4,5}(?:v\d+)?|W_[a-z0-9]+)(?!\w)", re.I)


def _identifier(value: str) -> str | None:
    raw = value.strip().rstrip(".,;")
    if raw.lower().startswith(("http://", "https://")):
        try:
            url = urlsplit(raw)
        except ValueError:
            return None
        if not url.hostname or url.username or url.password or url.query or url.fragment:
            return None  # never retain credentials, query strings or fragments
        host, path = url.hostname.lower(), unquote(url.path).strip("/")
        if re.search(r"[?#\s]", path) or host != url.netloc.lower():
            return None
        if host in ("doi.org", "dx.doi.org"):
            raw = path
        elif host in ("arxiv.org", "www.arxiv.org") and path.startswith(("abs/", "pdf/")):
            raw = path[4:].removesuffix(".pdf")
        elif host == "hub.valency.io" and path.startswith("works/"):
            raw = path[6:]
        else:
            return "https://" + host + "/" + path if path else None
    raw = re.sub(r"^(?:doi|arxiv):\s*", "", raw, flags=re.I)
    if _DOI.fullmatch(raw):
        return "doi:" + raw.lower()
    if _ARXIV.fullmatch(raw):
        return "arxiv:" + re.sub(r"v\d+$", "", raw.lower())  # v1 and the unversioned ID are the same paper
    if _WORK.fullmatch(raw):
        return "valency:" + raw
    return None


def _title(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def resource_urls(text: str) -> list[str]:
    """Public research links only. Exclude signed links and credentials."""
    links = []
    for match in RESOURCE_URL.finditer(html.unescape(text)):
        url = match.group().split("#")[0].rstrip(".")
        if len(url) <= 1024 and not re.search(r"[?@\\]|%3f|%40", url, re.I) and url not in links:
            links.append(url)
    return links


def _sources(payload):
    """Keep JSON papers separate, including JSON inside MCP text blocks."""
    if isinstance(payload, list):
        for part in payload:
            yield from _sources(part)
    elif isinstance(payload, dict):
        if payload.get("isError") or payload.get("is_error") or payload.get("error"):
            return
        if isinstance(payload.get("title"), str):
            # Avoid matching unrelated reference lists or abstract citations.
            fields = {"doi", "id", "workid", "paperid", "arxivid", "url", "link",
                      "externalids", "ids", "doiurl", "sourceid", "doiorurl", "valencyid",
                      "openalexworkid", "openalexid", "valencypaperid", "baseid"}
            evidence = [v for k, v in payload.items() if k.lower().replace("_", "") in fields]
            # Only extract URLs from this paper's own fields, never other
            # returned papers, references, or the model's paraphrase.
            parts = [v for k, v in payload.items() if isinstance(v, str) and k.lower().replace("_", "") in {
                "abstract", "summary", "description", "comment", "comments", "url",
                "link", "codeurl", "dataurl", "dataseturl", "repositoryurl"}]
            yield (_title(payload["title"]), json.dumps(evidence, ensure_ascii=False),
                   True, resource_urls("\n".join(parts)))
        else:
            for k, value in payload.items():
                if isinstance(value, (list, dict)) or k in ("text", "content", "result"):
                    yield from _sources(value)
    elif isinstance(payload, str):
        try:
            decoded = json.loads(payload)
        except ValueError:
            # For plain-text search results require the title in the same paragraph.
            for paragraph in re.split(r"\n\s*\n|\n(?=\s*\d+[.)]\s+)", payload):
                yield _title(paragraph), paragraph, False, []
        else:
            if isinstance(decoded, (dict, list)):
                yield from _sources(decoded)


def _matched_urls(title, identifier, sources):
    """None means no paper match. [] means it matched without a usable link."""
    for text, raw, structured, links in sources:
        if structured and title != text:
            continue
        if not structured and f" {title} " not in f" {text} ":
            continue
        ids = set()
        for match in _TOKEN.finditer(raw):
            token = match.group()
            if token.endswith(")") and token.count(")") > token.count("("):
                token = token[:-1]
            ids.add(_identifier(token))
        if identifier in ids:
            if structured:
                return links
            # An ambiguous paragraph can support neither a cross-paper
            # identifier match nor attribution of a resource to a paper.
            nonlinks = {i for i in ids if i and not RESOURCE_URL.fullmatch(i)}
            if nonlinks == {identifier}:
                return resource_urls(raw)
    return None


def verify(events: list[dict], cards: list[dict], allowed: list[str]) -> tuple[list[dict], list[dict]]:
    """Only trust completed tool calls from the allowed server in this invocation."""
    pending, results = {}, []
    for event in events:
        if not isinstance(event, dict) or event.get("isReplay"):
            continue
        msg = event.get("message") or {}
        blocks = msg.get("content", []) if isinstance(msg, dict) else []
        details = event.get("tool_use_result") if isinstance(event.get("tool_use_result"), dict) else {}
        if details.get("isError") or details.get("is_error") or details.get("error"):
            continue
        for b in blocks if isinstance(blocks, list) else ():
            if not isinstance(b, dict):
                continue
            if event.get("type") == "assistant" and b.get("type") == "tool_use":
                if b.get("name") in allowed and isinstance(b.get("id"), str) and b["id"]:
                    pending[b["id"]] = b["name"]
            if event.get("type") != "user" or b.get("type") != "tool_result":
                continue
            tid = b.get("tool_use_id")
            tool = pending.pop(tid, None) if isinstance(tid, str) else None
            raw = b.get("content")
            # A user message may bundle multiple results. Only use extra MCP
            # metadata when it can be linked unambiguously to this tool call.
            if len(blocks) == 1 and details.get("structuredContent"):
                raw = details["structuredContent"]
            if not tool or not raw or b.get("is_error") or b.get("isError"):
                continue
            digest = hashlib.sha256(json.dumps(raw, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            results.append(({"tool_use_id": tid, "tool": tool, "result_sha256": digest,
                             "matched_source_ids": [], "mock": False}, list(_sources(raw))))

    verified = []
    required = ("id", "title", "doi_or_url", "finding", "suggested_change")
    cards = cards if isinstance(cards, list) else []
    counts = Counter(c["id"] for c in cards if isinstance(c, dict) and isinstance(c.get("id"), str))
    for c in cards:
        if not isinstance(c, dict) or not all(isinstance(c.get(k), str) and c[k].strip()
                                              and len(c[k]) <= 2000 for k in required):
            continue
        if counts[c["id"]] != 1 or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", c["id"]):
            continue
        if any(re.search(r"https?://\S*[?#@]|\bbearer\s+\S+", c[k], re.I) for k in required):
            continue
        identity, title = _identifier(c["doi_or_url"]), _title(c["title"])
        if not identity or not title:
            continue
        for meta, sources in results:
            links = _matched_urls(title, identity, sources)
            if links is not None:
                meta["matched_source_ids"].append(identity)
                card = {k: c[k] for k in required}
                # Optional interpretation fields are model-reported, not
                # independently validated scientific findings.
                for k in ("basis", "method", "limitation"):
                    v = c.get(k)
                    if (isinstance(v, str) and 0 < len(v.strip()) <= 2000
                            and (k != "basis" or v in ("title", "abstract", "methods"))
                            and not re.search(r"https?://\S*[?#@]|\bbearer\s+\S+", v, re.I)):
                        card[k] = v.strip()
                card["year"] = c.get("year") if isinstance(c.get("year"), int) else None
                card.update(source_id=identity, tool=meta["tool"], tool_use_id=meta["tool_use_id"],
                            result_sha256=meta["result_sha256"], verified_urls=links, mock=False)
                verified.append(card)
                break
    return verified, [meta for meta, _ in results]


def citation_errors(evidence_ids, cards, use_literature: bool) -> list[str]:
    if not isinstance(evidence_ids, list) or not all(isinstance(i, str) for i in evidence_ids):
        return ["evidence_ids must be an array of strings"]
    if not use_literature:
        return ["evidence_ids must be empty without literature"] if evidence_ids else []
    if not evidence_ids or not set(evidence_ids) <= {c["id"] for c in cards}:
        return ["cite at least one verified card and only IDs from this iteration"]
    return []
