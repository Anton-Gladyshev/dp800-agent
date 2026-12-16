"""Full-text step: concrete settings from the open-access text of Valency-verified papers.

Valency returns metadata and abstracts. For the most relevant verified papers of an iteration this step
fetches the open-access PDF (arXiv, or Semantic Scholar's openAccessPdf), extracts the text with PyMuPDF and
asks a model for training settings, reported metrics and data links. Every value must come with a verbatim
quote that is found on the stated page; values whose quote cannot be located are dropped. Results are cached
per paper, so a paper is read once across iterations and arms.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

from scripts import find_data

S2 = "https://api.semanticscholar.org/graph/v1/paper/{}?fields=openAccessPdf,externalIds,isOpenAccess"
MAX_PDF_BYTES = 40_000_000
MAX_CHARS = 45_000
KEYWORDS = re.compile(r"learning rate|\blr\b|epoch|iteration|batch|optimi[sz]er|adam|sgd|loss|dice|cross.entropy|"
                      r"augment|crop|patch|resolution|pixel|encoder|backbone|pretrain|weight decay|schedul|"
                      r"\biou\b|accuracy|f1|data availab|code availab|github|zenodo|figshare|implementation|"
                      r"training|dataset|annotat|label", re.I)

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "values": {"type": "array", "maxItems": 40, "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"name": {"type": "string"}, "value": {"type": "string"},
                           "page": {"type": "integer"}, "quote": {"type": "string"}},
            "required": ["name", "value", "page", "quote"]}},
        "data_links": {"type": "array", "maxItems": 10, "items": {"type": "string"}},
    },
    "required": ["values", "data_links"],
}

NAMES = ("architecture, encoder or backbone, pretraining or initial weights, optimizer, learning rate, "
         "learning-rate schedule, weight decay, batch size, training steps or epochs, loss function and its weights, "
         "input or patch size, image scale or pixel size, normalisation, augmentation, test-time augmentation, "
         "post-processing, dataset size and split, classes, reported metrics (IoU, Dice, accuracy, phase-fraction "
         "error) with their values, hardware and training time")


def prompt(title: str, pages: list[tuple[int, str]]) -> str:
    body = "\n\n".join(f"[page {n}]\n{t}" for n, t in pages)
    return f"""Below is text from the paper "{title}", split into pages. Extract the concrete settings the
authors used and the results they report: {NAMES}.
Rules: report only what the text states. For every value give the page number and a short verbatim quote
(5 to 30 words, copied exactly, no ellipsis) from that page that contains the value. Skip anything not stated.
List URLs of data, code or weights exactly as written. Return JSON {{"values": [...], "data_links": [...]}}.

{body}"""


def _norm(s: str) -> str:
    s = re.sub(r"-\s*\n\s*", "", s)  # words split across lines
    return re.sub(r"\s+", " ", s).strip().lower()


def verify(values: list[dict], pages: dict[int, str]) -> list[dict]:
    """Keep values whose quote occurs on the stated page (or, corrected, on another page)."""
    norm = {n: _norm(t) for n, t in pages.items()}
    kept = []
    for v in values:
        q = _norm(str(v.get("quote", "")))
        if len(q) < 12:
            continue
        hit = [n for n, t in norm.items() if q in t]
        if hit:
            page = v.get("page") if v.get("page") in hit else hit[0]
            kept.append({**v, "page": page, "verified": True})
    return kept


def _get(url: str, headers=None, limit: int = MAX_PDF_BYTES) -> bytes | None:
    req = urllib.request.Request(url, headers={**find_data.UA, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read(limit + 1)
            return data if len(data) <= limit else None
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def locate_pdf(card: dict) -> tuple[str | None, str | None]:
    """(pdf_url, how) for an open-access full text, preferring arXiv."""
    aid = find_data.arxiv_id(card)
    doi = find_data._doi(card, [])
    s2 = None
    key = os.environ.get("S2_API_KEY")
    for ref in ([f"ARXIV:{aid}"] if aid else []) + ([f"DOI:{doi}"] if doi else []):
        b = _get(S2.format(ref), {"x-api-key": key} if key else None, limit=2_000_000)
        try:
            s2 = json.loads(b) if b else None
        except ValueError:
            s2 = None
        if s2:
            break
    aid = aid or ((s2 or {}).get("externalIds") or {}).get("ArXiv")
    if aid:
        return f"https://arxiv.org/pdf/{aid}", "arXiv PDF"
    url = ((s2 or {}).get("openAccessPdf") or {}).get("url")
    if url:
        return url, "Semantic Scholar openAccessPdf"
    return None, None


EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={}&format=json&resultType=lite"
PMC_OA = "https://pmc-oa-opendata.s3.amazonaws.com/{0}/{0}.json"  # NIH PMC Open Access dataset (AWS Open Data)


def _pmc_oa_pdf(doi: str) -> str | None:
    """PDF in the PMC Open Access dataset for a DOI. Publisher sites (e.g. Elsevier/Cell) refuse scripted
    downloads with 403 even for open-access papers; PMC serves the same open-licence PDF to scripts."""
    import urllib.parse
    b = _get(EPMC.format(urllib.parse.quote(f'DOI:"{doi}"')), limit=2_000_000)
    try:
        hits = json.loads(b).get("resultList", {}).get("result", []) if b else []
    except ValueError:
        return None
    pmcid = next((h.get("pmcid") for h in hits if h.get("pmcid")), None)
    if not pmcid or not re.fullmatch(r"PMC\d+", pmcid):
        return None
    url = None
    for v in range(1, 6):  # newest available version
        b = _get(PMC_OA.format(f"{pmcid}.{v}"), limit=2_000_000)
        try:
            rec = json.loads(b) if b else None
        except ValueError:
            rec = None
        if not rec:
            break
        url = rec.get("pdf_url") if rec.get("is_pmc_openaccess") else None
    prefix = "s3://pmc-oa-opendata/"
    if isinstance(url, str) and url.startswith(prefix):
        return "https://pmc-oa-opendata.s3.amazonaws.com/" + url[len(prefix):].split("?")[0]
    return None


def fetch_pdf(card: dict) -> tuple[bytes | None, str | None, str | None]:
    """(pdf bytes, url, how): arXiv or Semantic Scholar's open-access URL, then the PMC Open Access copy."""
    url, how = locate_pdf(card)
    tried = []
    if url:
        tried.append((url, how))
    doi = find_data._doi(card, [])
    if doi:
        pmc = _pmc_oa_pdf(doi)
        if pmc:
            tried.append((pmc, "PMC Open Access PDF"))
    for u, h in tried:
        pdf = _get(u)
        if pdf and pdf.startswith(b"%PDF"):
            return pdf, u, h
    return None, (tried[0][0] if tried else None), (tried[0][1] if tried else None)


def read_pages(pdf: bytes) -> dict[int, str]:
    import pymupdf
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return {i + 1: page.get_text() for i, page in enumerate(doc)}


def select(pages: dict[int, str]) -> list[tuple[int, str]]:
    """Methods, experiments, tables and availability statements first, within a character budget."""
    ranked = sorted(pages, key=lambda n: -len(KEYWORDS.findall(pages[n])))
    keep, total = [], 0
    for n in ranked:
        if total + len(pages[n]) > MAX_CHARS:
            continue
        keep.append(n)
        total += len(pages[n])
    return [(n, pages[n]) for n in sorted(keep)]


def card_key(card: dict) -> str:
    raw = card.get("source_id") or card.get("doi_or_url") or card.get("title", "")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)[:100]


def read_card(call, llm, a, it, card: dict, cache: Path) -> dict:
    """Return {'status', 'source', 'values', 'data_links'} for one verified paper, using the cache."""
    path = cache / f"{card_key(card)}.json"
    if path.exists():
        return json.loads(path.read_text())
    pdf, url, how = fetch_pdf(card)
    out = {"paper": card.get("title"), "valency_id": card.get("source_id") or card.get("doi_or_url"),
           "pdf_url": url, "source": how, "values": [], "data_links": []}
    if not pdf or not pdf.startswith(b"%PDF"):
        out["status"] = "no open-access full text" if not url else "PDF download failed"
    else:
        pages = read_pages(pdf)
        r = call(llm, a, it, "fulltext", prompt(card.get("title", ""), select(pages)), SCHEMA)
        values = r.data.get("values", []) if isinstance(r.data, dict) else []
        out["values"] = verify(values, pages)
        out["dropped_unverified"] = len(values) - len(out["values"])
        out["data_links"] = [u for u in r.data.get("data_links", []) if isinstance(u, str)][:10]
        out["status"] = "read"
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def enrich(call, llm, a, it, cards: list[dict], fatal=()) -> list[dict]:
    """Attach verified full-text values to the first fulltext_max_papers cards. Failures never stop a round."""
    cache = Path(a.get("fulltext_cache", "literature_cache/paper_cards"))
    for card in cards[: int(a.get("fulltext_max_papers", 3))]:
        try:
            got = read_card(call, llm, a, it, card, cache)
        except fatal:
            raise
        except Exception as e:  # a paper that cannot be read is skipped, the round continues
            print(f"Full text skipped for {card.get('title', '')[:60]}: {e}")
            continue
        if got.get("values"):
            card["full_text"] = {"source": got["source"], "values": got["values"]}
        if got.get("data_links"):
            card["full_text_data_links"] = got["data_links"]
    return cards
