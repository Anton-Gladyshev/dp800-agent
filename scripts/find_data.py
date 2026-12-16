"""Find and fetch public training data or pretrained weights cited in the materials literature.

Three stages, each usable on its own:

1. ``--search``   Valency (via Claude Code) with filtered and unfiltered semantic searches, citation and
                  similar-paper lookups, and author comments. Only papers
                  whose title and identifier match a live Valency response are kept.
2. ``--follow``   Resolve public links found in matched records, arXiv, publisher pages and DataCite.
                  Resolve GitHub, Zenodo and Figshare metadata through their public APIs.
3. ``--download`` Fetch the sources whose license is open (CC-BY/CC0/MIT/BSD/Apache/GPL) up to a size cap.
                  Kaggle and anything needing a login or an unknown license is listed, never fetched.

Valency returns paper metadata and abstracts only. Supplementary data comes from the links in stage 2.

python -m scripts.find_data --search --follow --out literature_data          # controller (needs claude)
python -m scripts.find_data --follow --download data/external --out literature_data --max-gb 5
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
import re
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from agent.evidence import RESOURCE_URL as LINK, resource_urls
from scripts import report_heading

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
# Exact supported identifiers, including Figshare's spaced CC names.
# Prefix matching would mistakenly accept CC-BY-NC, CC-BY-ND and custom terms.
OPEN = re.compile(
    r"^(?:cc[- ]?by(?:[- ](?:1\.0|2\.0|2\.5|3\.0|4\.0))?|cc(?:0|-zero)(?:[- ]1\.0)?|mit(?:-license)?|"
    r"bsd(?:-[23]-clause)?|apache(?:-2\.0)?|l?gpl(?:-(?:2\.0|2\.1|3\.0)(?:-only|-or-later)?)?|"
    r"mpl-2\.0|odc-by-1\.0|unlicense|isc)\Z", re.I)
UA = {"User-Agent": "dp800-agent-find-data/1.0"}
MICRONET_REPO = "https://github.com/nasa/pretrained-microscopy-models"
# General tools that papers cite or that arXiv HTML pages link to. They are not data or weights.
SKIP = re.compile(r"github\.com/(brucemiller/LaTeXML|fchollet/keras|keras-team|pytorch|tensorflow|qubvel/"
                  r"segmentation_models|scikit-learn|opencv|numpy|matplotlib|huggingface/transformers|MIC-DKFZ/nnUNet|PLOS/|"
                  r"dbworth/minimum-area)",
                  re.I)


def _get(url: str, timeout: int = 30, accept: str | None = None) -> bytes | None:
    req = urllib.request.Request(url, headers=dict(UA, **({"Accept": accept} if accept else {})))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(16 * 1024**2 + 1)
            return body if len(body) <= 16 * 1024**2 else None
    except (OSError, ValueError, http.client.HTTPException):
        return None


def _json(url: str):
    b = _get(url, accept="application/json")
    try:
        data = json.loads(b) if b else None
        return data if isinstance(data, (list, dict)) else None
    except ValueError:
        return None


# ---------------------------------------------------------------- stage 1: Valency
def paper_record(card: dict) -> dict:
    """Keep the live retrieval evidence separate from LLM interpretations."""
    return {k: card.get(k) for k in ("title", "year", "doi_or_url", "source_id", "tool",
                                      "tool_use_id", "result_sha256", "verified_urls")}


def search_prompt(queries: list[str], seed: str) -> str:
    return f"""Use the Valency research-paper tools to find papers that RELEASE labelled micrograph data or
pretrained models usable for segmenting steel or metal microstructures (SEM or optical: dual-phase steel,
martensite, ferrite, bainite, carbides, grain boundaries, metallography; microscopy-pretrained encoders).
Use multiple Valency tools.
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
ferrite/martensite U-Net. Set basis to title, abstract or methods according to what you read.
Include the reported method and a limitation for DP800. Use "unknown" for unavailable details."""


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
                papers.append(paper_record(c))
    return papers


# ---------------------------------------------------------------- stage 2: link following
def arxiv_id(p: dict, versioned: bool = False) -> str | None:
    for s in (p.get("doi_or_url") or "", p.get("source_id") or ""):
        if re.match(r"(doi:|https?://(dx\.)?doi\.org/)?10\.\d{4,9}/", s, re.I):
            continue  # a DOI such as 10.1016/j.matdes.2024.113031 contains arXiv-like digits
        m = re.fullmatch(r"(?:arxiv:\s*|https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/)?"
                         r"(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})(v\d+)?(?:\.pdf)?", s, re.I)
        if m:
            return m.group(1) + ((m.group(2) or "") if versioned else "")
    return None


def _doi(p: dict, texts: list[str]) -> str | None:
    raw = p.get("source_id") or p.get("doi_or_url") or ""
    doi = re.fullmatch(r"(?:doi:|https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[-._;()/:a-z0-9]+)", raw, re.I)
    if doi:
        return doi.group(1)
    for text in texts:
        doi = re.search(r"<arxiv:doi[^>]*>(10\.\d{4,9}/[-._;()/:a-z0-9]+)</arxiv:doi>", text, re.I)
        if doi:
            return doi.group(1)
    return None


def _datacite(doi: str):
    """Check each record's actual relationship. Search matches alone are insufficient."""
    q = urllib.parse.quote(f'relatedIdentifiers.relatedIdentifier:"{doi}"', safe=":")
    data = _json(f"https://api.datacite.org/dois?query={q}&page%5Bsize%5D=10")
    records = (data.get("data") or []) if isinstance(data, dict) else []
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("attributes"), dict):
            continue
        attr = record["attributes"]
        if (attr.get("types") or {}).get("resourceTypeGeneral") not in ("Dataset", "Collection", "Software", "Image", None):
            continue
        for rel in attr.get("relatedIdentifiers") or []:
            if not isinstance(rel, dict):
                continue
            linked = re.sub(r"^(?:doi:|https?://(?:dx\.)?doi\.org/)", "", str(rel.get("relatedIdentifier")), flags=re.I)
            if (linked.casefold() != doi.casefold() or str(rel.get("relatedIdentifierType")).upper() != "DOI"
                    or not rel.get("relationType")):
                continue
            url = attr.get("url") or f"https://doi.org/{attr.get('doi')}"
            if attr.get("doi") and isinstance(url, str) and re.fullmatch(r"https?://[\w.-]+/[^\s?#@]+", url):
                digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
                yield url, digest, {"paper_doi": doi, "record_doi": attr.get("doi"), "relation": rel["relationType"]}
            break


def datasets_citing(doi: str) -> list[str]:
    return [url for url, _, _ in _datacite(doi)]


def _origins(p: dict) -> dict[str, list[dict]]:
    """Map each URL to the particular retrieval(s) that contain that URL."""
    found = {}
    source_id = p.get("source_id") or p.get("doi_or_url")

    def add(url, kind, digest, document, **fields):
        if SKIP.search(url) or re.search(r"github\.com/(?:[^/]+)?$|/issues|/sponsors", url):
            return
        item = dict(kind=kind, source_id=source_id, document=document, sha256=digest, url=url, **fields)
        if item not in found.setdefault(url, []):
            found[url].append(item)

    if (p.get("tool_use_id") and p.get("tool") and p.get("source_id")
            and re.fullmatch("[0-9a-f]{64}", p.get("result_sha256") or "")):
        for u in p.get("verified_urls") or []:
            if isinstance(u, str) and resource_urls(u) == [u]:
                add(u, "Valency record", p["result_sha256"], source_id,
                    tool=p["tool"], tool_use_id=p["tool_use_id"])

    aid = arxiv_id(p, versioned=True)
    metadata = []

    def inspect(kind, document):
        body = _get(document)
        if not body:
            return
        text = body.decode("utf8", "replace")
        if kind == "arXiv metadata":
            metadata.append(text)
        digest = hashlib.sha256(body).hexdigest()
        for url in resource_urls(text):
            add(url, kind, digest, document)

    if aid:
        inspect("arXiv metadata", f"https://export.arxiv.org/api/query?id_list={aid}")
        inspect("arXiv HTML full text", f"https://arxiv.org/html/{aid}")
    doi = _doi(p, metadata)
    if doi:
        if not aid:
            inspect("publisher landing page", f"https://doi.org/{doi}")
        for url, digest, record in _datacite(doi):
            add(url, "DataCite", digest, record["record_doi"], **record)
    return found


def links_for(p: dict) -> tuple[list[str], list[str]]:
    found = _origins(p)
    return list(found), sorted({o["kind"] for origins in found.values() for o in origins})


def _figshare(article_id):
    art = _json(f"https://api.figshare.com/v2/articles/{article_id}") or {}
    lic = (art.get("license") or {}).get("name")
    files = [{"key": f["name"], "size": f["size"], "url": f["download_url"], "license": lic,
              "article_id": article_id, "checksum": "md5:" + f["computed_md5"] if f.get("computed_md5") else None}
             for f in art.get("files", [])]
    return files, lic, art.get("title")


RELEASE_FILE = re.compile(r"https://github\.com/(?:user-attachments/files/\d+|[\w-]+/[\w.-]+/releases/download/[^/\s)]+)/"
                          r"([\w.-]+\.(?:zip|tar|tgz|tar\.gz|png|tif|tiff|jpg|jpeg|csv|json|md))")


def _github_release_files(owner, repo):
    """Dataset files that a repository publishes in its releases (assets or attachment links in the notes)."""
    files, seen = [], set()
    releases = _json(f"https://api.github.com/repos/{owner}/{repo}/releases?per_page=5")
    for rel in (releases if isinstance(releases, list) else [])[:5]:
        if not isinstance(rel, dict):
            continue
        links = [(a.get("browser_download_url"), a.get("size")) for a in rel.get("assets", [])]
        links += [(m.group(0), None) for m in RELEASE_FILE.finditer(rel.get("body") or "")]
        for link, size in links:
            m = RELEASE_FILE.fullmatch(link or "")
            if m and m.group(1).lower() not in seen and m.group(1).lower() not in ("source.json", "repo.zip"):
                seen.add(m.group(1).lower())
                files.append({"key": m.group(1), "url": link, "size": size})
    return files[:20]


def _canonical(url: str) -> str:
    gh = re.match(r"https?://(?:www\.)?github\.com/([\w-]+)/([\w.-]+)(?:/|$)", url, re.I)
    if gh:
        repo = re.sub(r"\.git$", "", gh.group(2))
        return f"https://github.com/{gh.group(1)}/{repo}".lower()
    zen = re.match(r"https?://(?:www\.)?(?:zenodo\.org/records?/|doi\.org/10\.5281/zenodo\.)(\d+)(?:/|$)", url, re.I)
    if zen:
        return f"https://zenodo.org/records/{zen.group(1)}"
    return url


def resolve(url: str) -> dict:
    """Resolve a link to {kind, license, size_bytes, files, fetch}."""
    url = _canonical(url)
    out = {"url": url, "kind": "other", "license": None, "size_bytes": None, "files": [], "fetch": None}
    gh = re.fullmatch(r"https://github\.com/([\w-]+)/([\w.-]+)", url)
    zen = re.fullmatch(r"https://zenodo\.org/records/(\d+)", url)
    if gh:
        owner, repo = gh.groups()
        info = _json(f"https://api.github.com/repos/{owner}/{repo}")
        out["kind"] = "github"
        if info:
            out.update(license=(info.get("license") or {}).get("spdx_id"), size_bytes=info.get("size", 0) * 1024,
                       description=info.get("description"), fetch=f"https://github.com/{owner}/{repo}/archive/"
                       f"refs/heads/{info.get('default_branch', 'main')}.zip",
                       files=_github_release_files(owner, repo))
        if url == MICRONET_REPO:
            # The repository points to its encoder weights on S3. Fetch the ones our encoders can use.
            from seg.weights import MICRONET_ENCODERS, MICRONET_KINDS, microscopynet_url, weight_filename
            out["weights"] = [{"key": weight_filename(e, k), "url": microscopynet_url(e, k),
                               "encoder": e, "kind": k} for e in MICRONET_ENCODERS for k in MICRONET_KINDS]
            out["kind_detail"] = "MicroNet pretrained encoders"
    elif zen:
        rid = zen.group(1)
        rec = _json(f"https://zenodo.org/api/records/{rid}")
        out["kind"] = "zenodo"
        if rec:
            files = [{"key": f["key"], "size": f["size"], "url": f["links"].get("content") or f["links"]["self"],
                      "checksum": f.get("checksum")} for f in rec.get("files", [])]
            lic = rec.get("metadata", {}).get("license")
            out.update(license=lic.get("id") if isinstance(lic, dict) else lic, files=files,
                       size_bytes=sum(f["size"] for f in files), title=rec.get("metadata", {}).get("title"))
    elif re.match(r"https?://(?:[\w-]+\.)?figshare\.com/.*?/(\d{5,})", url):
        fid = re.search(r"figshare\.com/.*?/(\d{5,})", url).group(1)
        if "/collections/" in url:
            collection = _json(f"https://api.figshare.com/v2/collections/{fid}") or {}
            title = collection.get("title")
            lic = (collection.get("license") or {}).get("name")
            arts = _json(f"https://api.figshare.com/v2/collections/{fid}/articles?page_size=100") or []
            files, licenses = [], {}
            for article in arts:
                aid = str(article["id"])
                items, licenses[aid], _ = _figshare(aid)
                files.extend(dict(f, key=aid + "_" + f["key"]) for f in items)
            # Never infer the collection's license from its first article.
            # Mixed, unavailable or potentially truncated results require review.
            out["article_licenses"] = licenses
            unique = set(licenses.values())
            if not lic and len(unique) == 1:
                lic = next(iter(unique))
            if len(arts) >= 100 or not arts or any(not OPEN.match(str(term)) for term in unique):
                lic = None
                out["note"] = "Review individual article licenses and collection completeness"
        else:
            files, lic, title = _figshare(fid)
        out.update(kind="figshare", license=lic, files=files, size_bytes=sum(f["size"] for f in files), title=title)
    elif "kaggle.com" in url:
        out.update(kind="kaggle", note="needs a Kaggle login; fetch manually")
    elif "mendeley.com" in url or "nist.gov" in url or "huggingface.co" in url:
        out.update(kind=re.search(r"(mendeley|nist|huggingface|figshare)", url).group(1), note="check the page manually")
    return out


def follow(papers: list[dict]) -> list[dict]:
    rows = []
    for p in papers:
        links = _origins(p)
        seen_in = sorted({o["kind"] for origins in links.values() for o in origins})
        p["links_found_in"] = seen_in
        p["sources"] = []
        for u, origins in links.items():
            try:
                source = resolve(u)
            except (TypeError, KeyError, ValueError, AttributeError):
                source = dict(url=u, kind="other", license=None, size_bytes=None, note="unusable source metadata")
            p["sources"].append(dict(source, origins=origins))
        rows.append(p)
        print(f"{p.get('source_id') or p.get('doi_or_url')}: {len(links)} data/code links ({', '.join(seen_in) or 'abstract only'})")
        time.sleep(1)  # be polite to arXiv
    return rows


# ---------------------------------------------------------------- stage 3: download
def local_name(url: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", url.split("://")[-1])[:100]
    return slug + "_" + hashlib.sha256(url.encode()).hexdigest()[:12]


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "record"
        with temp.open("w", encoding="utf-8") as f:
            json.dump(value, f, indent=1)
        os.replace(temp, path)


@contextmanager
def _cache_lock(dest: Path):
    """Serialize cache validation and publication, including shared weight files."""
    with (dest / ".dp800-download.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield  # closing the file also releases the OS lock on process exit


def _targets(s: dict, dest: Path, folder: Path) -> list:
    """Derive destinations locally. Only the known NASA files may enter the shared weight cache."""
    targets = []
    if s["kind"] == "github":
        if not (re.fullmatch(r"https://github\.com/[\w-]+/[\w.-]+", s["url"])
                and str(s.get("fetch")).startswith(s["url"] + "/archive/")):
            raise ValueError("invalid GitHub archive URL")
        targets.append(({"key": "repo.zip", "url": s["fetch"]}, folder / "repo.zip"))
        if not s.get("weights"):  # datasets often live in release files rather than the repository
            for item in s.get("files", []):
                if not RELEASE_FILE.fullmatch(item.get("url", "")) or RELEASE_FILE.fullmatch(item["url"]).group(1) != item["key"]:
                    raise ValueError("unexpected GitHub release file")
                targets.append((item, folder / item["key"]))
    else:
        hosts = {"zenodo": {"zenodo.org"}, "figshare": {"figshare.com", "ndownloader.figshare.com"}}
        for item in s["files"]:
            url = urllib.parse.urlsplit(item["url"])
            if url.scheme != "https" or url.netloc not in hosts[s["kind"]] or url.query or url.fragment:
                raise ValueError("unexpected file host or signed URL")
            key = item["key"]
            if not key or "/" in key or "\\" in key or ":" in key or key.lower() in (".", "..", "source.json"):
                raise ValueError("invalid source filename")
            if "license" in item and not OPEN.match(str(item["license"])):
                raise ValueError("unsupported article license")
            targets.append((item, folder / key))
    for w in s.get("weights", []):
        from seg.weights import microscopynet_url, weight_filename
        encoder, kind = w["encoder"], w["kind"]
        if (s["url"].lower() != MICRONET_REPO or w["key"] != weight_filename(encoder, kind)
                or w["url"] != microscopynet_url(encoder, kind)):
            raise ValueError("unexpected MicroNet weight")
        targets.append((w, dest / "microscopynet" / w["key"]))
    if not targets or len({str(path).casefold() for _, path in targets}) != len(targets):
        raise ValueError("empty or duplicate source file list")
    if any(path.is_symlink() or path.parent.is_symlink() for _, path in targets):
        raise ValueError("refusing symlink in download cache")
    return targets


def _cached(marker, targets, source_url):
    try:
        record = json.loads(marker.read_text())
        items = record["artifacts"]
        if record["url"] != source_url or len(items) != len(targets):
            return None
        for (f, path), item in zip(targets, items):
            if (item["url"] != f["url"] or item["key"] != f["key"] or item["path"] != path.as_posix()
                    or item.get("checksum") != f.get("checksum")
                    or item["size_bytes"] != path.stat().st_size or item["size_bytes"] <= 0
                    or f.get("size", item["size_bytes"]) != item["size_bytes"]):
                return None
            sha = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    sha.update(chunk)
            if sha.hexdigest() != item["sha256"]:
                return None
        return items
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return None


class _Transfer:
    """A transfer limit shared by every file, including failed attempts and weights."""
    def __init__(self, max_bytes):
        self.remaining = self.max_bytes = max_bytes

    def stream(self, item, path):
        if self.remaining <= 0 or int(item.get("size") or 0) > self.remaining:
            raise ValueError("transfer cap reached")
        sha = hashlib.sha256()
        checksum = item.get("checksum")
        if checksum:
            algorithm, expected = checksum.lower().split(":", 1)
            if algorithm not in ("md5", "sha1", "sha256", "sha512"):
                raise ValueError("unsupported published checksum")
            upstream = hashlib.new(algorithm)
        size = 0
        with urllib.request.urlopen(urllib.request.Request(item["url"], headers=UA), timeout=60) as response:
            length = response.headers.get("Content-Length")
            length = int(length) if length is not None else None
            if length is not None and length > self.remaining:
                raise ValueError("transfer cap reached")
            if response.headers.get("Content-Type", "").lower().startswith("text/html"):
                raise ValueError("received an HTML page instead of the requested file")
            with path.open("wb") as target:
                while self.remaining:
                    chunk = response.read(min(1024 * 1024, self.remaining))
                    if not chunk:
                        break
                    self.remaining -= len(chunk)
                    size += len(chunk)
                    sha.update(chunk)
                    if checksum:
                        upstream.update(chunk)
                    target.write(chunk)
            if self.remaining <= 0 and length != size:
                raise ValueError("transfer cap reached before confirming end of file")
        if not size or any(n is not None and n != size for n in (length, item.get("size"))):
            raise ValueError("download length mismatch")
        if checksum and upstream.hexdigest() != expected:
            raise ValueError("published checksum mismatch")
        return {"key": item["key"], "url": item["url"], "sha256": sha.hexdigest(),
                "size_bytes": size, "checksum": checksum}


def _fetch_source(s: dict, entry: dict, dest: Path, budget: _Transfer):
    folder = Path(entry["dest"])
    marker = folder / "SOURCE.json"
    targets = _targets(s, dest, folder)
    artifacts = _cached(marker, targets, s["url"])
    status = "already present"
    if not artifacts:
        status = "downloaded"
        # Finish and verify the whole group before publishing any file.
        artifacts = []
        with tempfile.TemporaryDirectory(dir=dest) as stage:
            for i, (f, path) in enumerate(targets):
                artifact = budget.stream(f, Path(stage) / str(i))
                artifact["path"] = path.as_posix()
                artifacts.append(artifact)
            for i, (_, path) in enumerate(targets):
                path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(Path(stage) / str(i), path)
    weights = {w["key"] for w in s.get("weights", [])}
    hashes = {x["key"]: x["sha256"] for x in artifacts if x["key"] in weights}
    verified = dict(status=status, artifacts=artifacts, weight_sha256=hashes,
                    size_bytes=sum(f["size_bytes"] for f in artifacts))
    if status == "downloaded":
        atomic_json(marker, {**entry, **verified, "source": s})
    if not weights:  # a dataset: unpack archives and list image folders for training-only use
        _extract(folder, 4 * max(budget.max_bytes, 1))
        verified["inventory"] = inventory(folder)
    entry.update(verified)


IMAGE_EXT = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")
EXTRACT_DIR = "x"


def _extract(folder: Path, max_bytes: int) -> None:
    """Unpack zip/tar archives of a fetched dataset once into folder/x/<archive>/. Unsafe members are skipped."""
    import tarfile
    import zipfile
    for archive in sorted(p for p in folder.iterdir() if p.is_file()):
        name = archive.name.lower()
        out = folder / EXTRACT_DIR / re.sub(r"[^A-Za-z0-9_.-]", "_", archive.name)
        if (out / ".done").exists():
            continue
        try:
            if name.endswith(".zip") and zipfile.is_zipfile(archive):
                with zipfile.ZipFile(archive) as z:
                    members = [m for m in z.infolist() if not m.is_dir()]
                    total = 0
                    for m in members:
                        parts = m.filename.replace("\\", "/").split("/")
                        if m.filename.startswith("/") or ".." in parts or (m.external_attr >> 16) & 0o170000 == 0o120000:
                            continue
                        total += m.file_size
                        if total > max_bytes:
                            raise ValueError("archive larger than the extraction budget")
                        target = out.joinpath(*[p for p in parts if p])
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with z.open(m) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            elif re.search(r"\.(tar|tar\.gz|tgz|tar\.bz2|tar\.xz)$", name) and tarfile.is_tarfile(archive):
                with tarfile.open(archive) as t:
                    total = 0
                    for m in t.getmembers():
                        parts = m.name.split("/")
                        if not m.isfile() or m.name.startswith("/") or ".." in parts:
                            continue
                        total += m.size
                        if total > max_bytes:
                            raise ValueError("archive larger than the extraction budget")
                        target = out.joinpath(*[p for p in parts if p])
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with t.extractfile(m) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            else:
                continue
        except (OSError, ValueError, EOFError, zipfile.BadZipFile, tarfile.TarError):
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / ".done").write_text("ok")


def inventory(folder: Path, limit: int = 60) -> list[dict]:
    """Directories that contain images, so an agent can name image and mask folders for training."""
    rows = []
    for d, _, files in sorted(os.walk(folder)):
        imgs = sorted(f for f in files if f.lower().endswith(IMAGE_EXT))
        if not imgs:
            continue
        rel = Path(d).relative_to(folder).as_posix()
        rows.append({"dir": rel, "n_images": len(imgs),
                     "ext": sorted({Path(f).suffix.lower() for f in imgs}), "examples": imgs[:3]})
        if len(rows) >= limit:
            break
    return rows


def download(rows: list[dict], dest: Path, max_bytes: int) -> list[dict]:
    dest.mkdir(parents=True, exist_ok=True)
    log, budget = [], _Transfer(max_bytes)
    with _cache_lock(dest):
        for p in rows:
            for s in p["sources"]:
                paper = p.get("source_id") or p.get("doi_or_url")
                entry = dict(paper=p.get("title"), url=s["url"], license=s.get("license"),
                             valency_paper=paper, dest=(dest / local_name(s["url"])).as_posix())
                before = budget.remaining
                if s["kind"] not in ("github", "zenodo", "figshare"):
                    entry["status"] = f"skipped: {s['kind']} is not an API source"
                elif not OPEN.match(str(s.get("license"))):
                    entry["status"] = "skipped: unsupported, ambiguous or missing license"
                elif not paper or not any(o.get("source_id") == paper and _canonical(o.get("url", "")) == s["url"] and
                                          re.fullmatch(r"[a-f0-9]{64}", o.get("sha256") or "")
                                          for o in s.get("origins", [])):
                    entry["status"] = "skipped: missing paper-link evidence"
                else:
                    try:
                        _fetch_source(s, entry, dest, budget)
                    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
                        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                        entry["status"] = f"failed: {reason}"
                entry["transferred_bytes"] = before - budget.remaining
                log.append(entry)
                print(f"{entry['status']}: {s['url']}")
    return log


def markdown(rows: list[dict]) -> str:
    lines = [report_heading("Data and weights found through Valency"), "",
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
        atomic_json(out / "papers.json", papers)
    if a.follow:
        papers = json.loads((out / "papers.json").read_text())
        rows = follow(papers)
        atomic_json(out / "sources.json", rows)
        (out / "sources.md").write_text(markdown(rows))
    if a.download:
        rows = json.loads(Path(a.sources or out / "sources.json").read_text())
        log = download(rows, Path(a.download), int(a.max_gb * 1e9))
        atomic_json(out / "download_log.json", log)
        if a.json_log:
            print(json.dumps(log))


if __name__ == "__main__":
    main()
