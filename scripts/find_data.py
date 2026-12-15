"""Find and fetch public training data or pretrained weights cited in the materials literature.

Three stages, each usable on its own:

1. ``--search``   Valency (via Claude Code, like the agent's literature step): semantic search restricted to
                  materials science (cond-mat.mtrl-sci) plus the papers citing the dataset paper. Only papers
                  whose title and identifier match a live Valency response are kept.
2. ``--follow``   Link following, no LLM: for each paper read the arXiv metadata and HTML full text (when
                  available) and collect GitHub, Zenodo, Figshare, Kaggle, NIST and Mendeley links. GitHub and
                  Zenodo entries are resolved through their public APIs to a license, a size and file list.
3. ``--download`` Fetch the sources whose license is open (CC-BY/CC0/MIT/BSD/Apache/GPL) up to a size cap.
                  Kaggle and anything needing a login or an unknown license is listed, never fetched.

Valency returns paper metadata and abstracts only. Supplementary data comes from the links in stage 2.

python -m scripts.find_data --search --follow --out literature_data          # controller (needs claude)
python -m scripts.find_data --follow --download data/external --out literature_data --max-gb 5
"""
from __future__ import annotations

import argparse
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DATASET_PAPER = "arXiv:2401.01147"  # Zenodo 11224127, the DP800 benchmark source
QUERIES = [
    "dual-phase steel martensite ferrite segmentation dataset",
    "metallographic image segmentation benchmark dataset steel",
    "steel microstructure SEM micrograph dataset publicly available",
    "pretrained encoder microscopy segmentation transfer learning",
    "MetalDAM ultrahigh carbon steel micrograph database segmentation",
    "bainite martensite carbide SEM segmentation annotated images",
    "grain boundary segmentation micrograph dataset open source",
    "EBSD SEM correlative phase segmentation steel labels",
]
OPEN = re.compile(r"^(cc-?by|cc0|cc-zero|mit|bsd|apache|gpl|lgpl|mpl|odc|unlicense|isc)", re.I)
LINK = re.compile(r"https?://(?:www\.)?(github\.com|zenodo\.org|doi\.org/10\.5281/zenodo|figshare\.com|"
                  r"kaggle\.com|materialsdata\.nist\.gov|data\.mendeley\.com|huggingface\.co)"
                  r"""[^\s\\"'<>)\]},;]*""", re.I)
UA = {"User-Agent": "dp800-agent-find-data/1.0"}
WEIGHT_ENCODERS = ("resnet34", "resnet50")  # encoders in agent/schema.py with MicroNet weights
# General tools that papers cite or that arXiv HTML pages link to. They are not data or weights.
SKIP = re.compile(r"github\.com/(brucemiller/LaTeXML|fchollet/keras|keras-team|pytorch|tensorflow|qubvel/"
                  r"segmentation_models|scikit-learn|opencv|numpy|matplotlib|huggingface/transformers|MIC-DKFZ/nnUNet|PLOS/|"
                  r"dbworth/minimum-area)",
                  re.I)


def _get(url: str, timeout: int = 30, accept: str | None = None) -> bytes | None:
    req = urllib.request.Request(url, headers=dict(UA, **({"Accept": accept} if accept else {})))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def _json(url: str):
    b = _get(url, accept="application/json")
    try:
        return json.loads(b) if b else None
    except ValueError:
        return None


# ---------------------------------------------------------------- stage 1: Valency
def search_prompt(queries: list[str], seed: str) -> str:
    return f"""Use the Valency research-paper tools to find papers that RELEASE labelled micrograph data or
pretrained models usable for segmenting steel or metal microstructures (SEM or optical: dual-phase steel,
martensite, ferrite, bainite, carbides, grain boundaries, metallography; microscopy-pretrained encoders).
Use several Valency tools, not only one:
- semantic_search_papers for each query {json.dumps(queries)}, once with category "cond-mat.mtrl-sci" and once
  with no category, so PubMed records from data journals (Scientific Data, Data in Brief) are included;
- find_similar_papers seeded with {seed} and with the best steel dataset paper you find;
- get_citing_papers for {seed};
- search_by_comments for author notes that announce data, e.g. '(zenodo OR github OR figshare) (steel OR micrograph)'.
Copy titles and identifiers exactly from the tool results. Use the paper's "id" field verbatim in doi_or_url,
including any version suffix such as v1. For a PubMed record give its DOI. For a citing paper outside the
corpus use its openalex_work_id URL verbatim. Never invent papers or links.
Return up to 8 papers most likely to share data or weights as evidence cards, preferring dataset papers. In
"finding" quote any data or code hint from the abstract or comments verbatim (URLs exactly as given), or
write "no data hint". In "suggested_change" say how the data or weights could help a 2-class
ferrite/martensite U-Net."""


def search(model: str, tools: list[str], rounds: list[list[str]]) -> list[dict]:
    from agent import prompts
    from agent.llm import ClaudeCLI
    llm = ClaudeCLI(literature_tools=tools, max_budget_usd_per_call=2.0)
    papers, seen = [], set()
    for qs in rounds:
        r = llm.run(search_prompt(qs, DATASET_PAPER), model, system=prompts.SYSTEM, schema=prompts.LIT_SCHEMA,
                    use_literature_tools=True, max_turns=20)
        print(f"Valency round: {len(r.verified_cards)} verified papers, ${r.cost_usd:.2f}, error={r.error}")
        for c in r.verified_cards:
            key = c.get("source_id") or c["doi_or_url"]
            if key not in seen:
                seen.add(key)
                papers.append({k: c.get(k) for k in ("title", "year", "doi_or_url", "source_id", "finding", "tool")})
    return papers


# ---------------------------------------------------------------- stage 2: link following
def arxiv_id(p: dict) -> str | None:
    for s in (p.get("source_id") or "", p.get("doi_or_url") or ""):
        if re.match(r"(doi:|https?://(dx\.)?doi\.org/)?10\.\d{4,9}/", s, re.I):
            continue  # a DOI such as 10.1016/j.matdes.2024.113031 contains arXiv-like digits
        m = re.search(r"(?<![\d.])(\d{4}\.\d{4,5})(v\d+)?(?!\d)|([a-z\-]+/\d{7})", s, re.I)
        if m:
            return m.group(1) or m.group(3)
    return None


def _clean(url: str) -> str:
    url = re.sub(r"(\\[nrt]|\s)+$", "", html.unescape(url)).rstrip(".")
    return url.split("#")[0]


def _doi(p: dict, texts: list[str]) -> str | None:
    """The paper's DOI from the card, or from the arXiv metadata (journal DOI)."""
    raw = p.get("doi_or_url") or p.get("source_id") or ""
    m = re.match(r"(?:doi:|https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/\S+)", raw, re.I)
    if m:
        return m.group(1)
    for t in texts:
        m = re.search(r"<arxiv:doi[^>]*>(10\.[^<]+)</arxiv:doi>", t)
        if m:
            return m.group(1)
    return None


def datasets_citing(doi: str) -> list[str]:
    """Data records (Figshare, Zenodo, institutional repositories) that DataCite links to this paper DOI."""
    q = urllib.parse.quote(f'relatedIdentifiers.relatedIdentifier:"{doi}"', safe=":")
    d = _json(f"https://api.datacite.org/dois?query={q}&page%5Bsize%5D=10")
    out = []
    for x in (d or {}).get("data", []):
        a = x.get("attributes", {})
        if a.get("types", {}).get("resourceTypeGeneral") in ("Dataset", "Collection", "Software", "Image", None):
            out.append(a.get("url") or f"https://doi.org/{a.get('doi')}")
    return out


def links_for(p: dict) -> tuple[list[str], list[str]]:
    texts, seen_in = [p.get("finding") or ""], []
    aid = arxiv_id(p)
    if aid:
        meta = _get(f"http://export.arxiv.org/api/query?id_list={aid}")
        if meta:
            texts.append(meta.decode("utf8", "replace")); seen_in.append("arXiv metadata")
        full = _get(f"https://arxiv.org/html/{aid}")
        if full:
            texts.append(full.decode("utf8", "replace")); seen_in.append("arXiv HTML full text")
    doi = _doi(p, texts)
    if doi and not aid:
        page = _get(f"https://doi.org/{doi}")
        if page:
            texts.append(page.decode("utf8", "replace")); seen_in.append("publisher landing page")
    found = []
    if doi:
        linked = datasets_citing(doi)
        if linked:
            seen_in.append("DataCite records linked to the paper DOI")
        found += linked
    for t in texts:
        for m in LINK.finditer(t):
            u = _clean(m.group(0))
            if u not in found and not SKIP.search(u) and not re.search(r"github\.com/(?:[^/]+)?$|arxiv|/issues|/sponsors", u):
                found.append(u)
    return found, seen_in


def resolve(url: str) -> dict:
    """Resolve a link to {kind, license, size_bytes, files, fetch}."""
    out = {"url": url, "kind": "other", "license": None, "size_bytes": None, "files": [], "fetch": None}
    gh = re.match(r"https?://(?:www\.)?github\.com/([^/]+)/([^/#?]+)", url, re.I)
    zen = re.search(r"zenodo\.org/(?:records?|record)/(\d+)|zenodo\.(\d+)", url, re.I)
    if gh:
        owner, repo = gh.group(1), re.sub(r"\.git$", "", gh.group(2))
        info = _json(f"https://api.github.com/repos/{owner}/{repo}")
        out.update(kind="github", url=f"https://github.com/{owner}/{repo}")
        if info:
            out.update(license=(info.get("license") or {}).get("spdx_id"), size_bytes=info.get("size", 0) * 1024,
                       description=info.get("description"), fetch=f"https://github.com/{owner}/{repo}/archive/"
                       f"refs/heads/{info.get('default_branch', 'main')}.zip")
        if (owner.lower(), repo.lower()) == ("nasa", "pretrained-microscopy-models"):
            # The repository points to its encoder weights on S3. Fetch the ones our encoders can use.
            from seg.weights import microscopynet_url
            out["weights"] = [{"key": microscopynet_url(e, k).rsplit("/", 1)[1], "url": microscopynet_url(e, k)}
                              for e in WEIGHT_ENCODERS for k in ("micronet", "image-micronet")]
            out["kind_detail"] = "MicroNet pretrained encoders"
    elif zen:
        rid = zen.group(1) or zen.group(2)
        rec = _json(f"https://zenodo.org/api/records/{rid}")
        out.update(kind="zenodo", url=f"https://zenodo.org/records/{rid}")
        if rec:
            files = [{"key": f["key"], "size": f["size"], "url": f["links"]["self"]} for f in rec.get("files", [])]
            lic = rec.get("metadata", {}).get("license")
            out.update(license=lic.get("id") if isinstance(lic, dict) else lic, files=files,
                       size_bytes=sum(f["size"] for f in files), title=rec.get("metadata", {}).get("title"))
    elif re.search(r"figshare\.com/collections/.*?/(\d{5,})", url):
        cid = re.search(r"figshare\.com/collections/.*?/(\d{5,})", url).group(1)
        col = _json(f"https://api.figshare.com/v2/collections/{cid}") or {}
        arts = _json(f"https://api.figshare.com/v2/collections/{cid}/articles?page_size=100") or []
        files = []
        for a in arts:
            art = _json(f"https://api.figshare.com/v2/articles/{a['id']}") or {}
            files += [{"key": f["name"], "size": f["size"], "url": f["download_url"]} for f in art.get("files", [])]
        lic = (col.get("license") or {}).get("name") or next(
            ((_json(f"https://api.figshare.com/v2/articles/{a['id']}") or {}).get("license", {}).get("name")
             for a in arts[:1]), None)
        out.update(kind="figshare", license=lic, files=files, size_bytes=sum(f["size"] for f in files),
                   title=col.get("title"))
    elif re.search(r"figshare\.com/.*?/(\d{5,})", url):
        aid = re.search(r"figshare\.com/.*?/(\d{5,})", url).group(1)
        art = _json(f"https://api.figshare.com/v2/articles/{aid}")
        out.update(kind="figshare")
        if art:
            files = [{"key": f["name"], "size": f["size"], "url": f["download_url"]} for f in art.get("files", [])]
            out.update(license=(art.get("license") or {}).get("name"), files=files,
                       size_bytes=sum(f["size"] for f in files), title=art.get("title"))
    elif "kaggle.com" in url:
        out.update(kind="kaggle", note="needs a Kaggle login; fetch manually")
    elif "mendeley.com" in url or "nist.gov" in url or "huggingface.co" in url:
        out.update(kind=re.search(r"(mendeley|nist|huggingface|figshare)", url).group(1), note="check the page manually")
    return out


def follow(papers: list[dict]) -> list[dict]:
    rows = []
    for p in papers:
        links, seen_in = links_for(p)
        p["links_found_in"] = seen_in
        p["sources"] = [resolve(u) for u in links]
        rows.append(p)
        print(f"{p.get('source_id') or p.get('doi_or_url')}: {len(links)} data/code links ({', '.join(seen_in) or 'abstract only'})")
        time.sleep(1)  # be polite to arXiv
    return rows


# ---------------------------------------------------------------- stage 3: download
def local_name(url: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", url.split("://")[1])[:120]


def download(rows: list[dict], dest: Path, max_bytes: int) -> list[dict]:
    dest.mkdir(parents=True, exist_ok=True)
    log, used = [], 0
    for p in rows:
        for s in p["sources"]:
            name = local_name(s["url"])
            entry = {"paper": p.get("title"), "url": s["url"], "license": s["license"], "dest": str(dest / name)}
            entry["valency_paper"] = p.get("source_id") or p.get("doi_or_url")
            if s["kind"] not in ("github", "zenodo", "figshare"):
                entry["status"] = f"skipped: {s['kind']} ({s.get('note', 'not an API source')})"
            elif not (s["license"] and OPEN.match(str(s["license"]))):
                entry["status"] = f"skipped: license {s['license']!r} is not a known open license"
            elif s["size_bytes"] and used + s["size_bytes"] > max_bytes:
                entry["status"] = f"skipped: {s['size_bytes']/1e9:.2f} GB exceeds the remaining cap"
            elif (dest / name / "SOURCE.json").exists() and all(
                    (dest / "microscopynet" / w["key"]).exists() for w in s.get("weights", [])):
                entry["status"] = "already present"
            else:
                (dest / name).mkdir(parents=True, exist_ok=True)
                targets = [(s["fetch"], dest / name / "repo.zip")] if s["kind"] == "github" else \
                    [(f["url"], dest / name / Path(f["key"]).name) for f in s["files"]]
                # Weights go to one shared folder that the training code reads (seg/model.py).
                targets += [(w["url"], dest / "microscopynet" / w["key"]) for w in s.get("weights", [])]
                ok = True
                for u, target in targets:
                    try:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if not target.exists():
                            urllib.request.urlretrieve(u, target)
                    except (urllib.error.URLError, OSError) as e:
                        ok = False
                        entry["status"] = f"failed: {e}"
                if ok:
                    used += s["size_bytes"] or 0
                    entry["status"] = "downloaded"
                    (dest / name / "SOURCE.json").write_text(json.dumps({**entry, "source": s}, indent=1))
            log.append(entry)
            print(f"{entry['status']}: {s['url']}")
    return log


def markdown(rows: list[dict]) -> str:
    lines = ["# Data and weights found through Valency", "",
             "Stage 1 (Valency) gives the paper. Stage 2 (link following) gives the source, license and size.", "",
             "| Paper | Year | Source | Kind | License | Size |", "| --- | --- | --- | --- | --- | --- |"]
    for p in rows:
        ident = p.get("source_id") or p.get("doi_or_url")
        if not p["sources"]:
            lines.append(f"| {p['title']} ({ident}) | {p.get('year')} | none found | | | |")
        for s in p["sources"]:
            size = f"{s['size_bytes']/1e6:.0f} MB" if s.get("size_bytes") else "?"
            lines.append(f"| {p['title']} ({ident}) | {p.get('year')} | {s['url']} | {s['kind']} | {s['license']} | {size} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", action="store_true", help="stage 1: Valency search (needs Claude Code + Valency)")
    ap.add_argument("--follow", action="store_true", help="stage 2: follow arXiv/DOI pages to data and code links")
    ap.add_argument("--download", metavar="DIR", help="stage 3: fetch open-licensed sources into DIR")
    ap.add_argument("--out", default="literature_data", help="folder for papers.json, sources.json and sources.md")
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--tools", default="mcp__plugin_valency_valency")
    ap.add_argument("--max-gb", type=float, default=5.0)
    ap.add_argument("--json-log", action="store_true", help="print the download log as one JSON line")
    ap.add_argument("--sources", help="sources.json to download from (default: OUT/sources.json)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.search:
        rounds = [QUERIES[:3], QUERIES[3:]]
        papers = search(a.model, a.tools.split(","), rounds)
        (out / "papers.json").write_text(json.dumps(papers, indent=1))
    if a.follow:
        papers = json.loads((out / "papers.json").read_text())
        rows = follow(papers)
        (out / "sources.json").write_text(json.dumps(rows, indent=1))
        (out / "sources.md").write_text(markdown(rows))
    if a.download:
        rows = json.loads(Path(a.sources or out / "sources.json").read_text())
        log = download(rows, Path(a.download), int(a.max_gb * 1e9))
        (out / "download_log.json").write_text(json.dumps(log, indent=1))
        if a.json_log:
            print(json.dumps(log))


if __name__ == "__main__":
    main()
