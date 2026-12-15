"""Literature search for the agents: Semantic Scholar first, arXiv as fallback.

Results are cached on disk (agent/lit_cache/) so a query returns the same papers
when an agent run is repeated or resumed.
"""
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

CACHE = Path(__file__).parent / "lit_cache"
UA = {"User-Agent": "dp800-seg-research-agent/0.1"}


def _cached(key, fn):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    res = fn()
    if res:
        f.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def _semantic_scholar(query, n):
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {"query": query, "limit": n,
              "fields": "title,year,venue,citationCount,abstract,externalIds,tldr"}
    for attempt in range(4):
        r = requests.get(url, params=params, headers=UA, timeout=30)
        if r.status_code == 429:
            time.sleep(3 * (attempt + 1)); continue
        r.raise_for_status()
        out = []
        for p in r.json().get("data", []):
            ids = p.get("externalIds") or {}
            out.append(dict(title=p.get("title"), year=p.get("year"), venue=p.get("venue"),
                            citations=p.get("citationCount"),
                            doi=ids.get("DOI"), arxiv=ids.get("ArXiv"),
                            tldr=(p.get("tldr") or {}).get("text"),
                            abstract=(p.get("abstract") or "")[:1200]))
        return out
    return []


def _arxiv(query, n):
    r = requests.get("http://export.arxiv.org/api/query", headers=UA, timeout=30,
                     params={"search_query": f"all:{query}", "max_results": n, "sortBy": "relevance"})
    r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(r.text).findall("a:entry", ns):
        out.append(dict(title=" ".join(e.findtext("a:title", "", ns).split()),
                        year=int(e.findtext("a:published", "0000", ns)[:4]), venue="arXiv",
                        arxiv=e.findtext("a:id", "", ns).rsplit("/", 1)[-1],
                        abstract=" ".join(e.findtext("a:summary", "", ns).split())[:1200]))
    return out


def search(query: str, max_results: int = 6) -> dict:
    n = max(1, min(int(max_results), 10))
    for name, fn in (("semantic_scholar", _semantic_scholar), ("arxiv", _arxiv)):
        try:
            res = _cached(f"{name}|{query}|{n}", lambda: fn(query, n))
            if res:
                return {"source": name, "query": query, "papers": res}
        except Exception as e:  # network / rate limit: try next source
            err = f"{name}: {e}"
    return {"source": None, "query": query, "papers": [], "error": locals().get("err", "no results")}
