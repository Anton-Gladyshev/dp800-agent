"""Figure step for line 2: microstructure numbers read from the micrographs in synthesis-route papers.

Adapted from the matextract book (https://matextract.pub, MIT licence), chapter on extracting data from
figures: locate figures and their captions in the PDF, crop them, and ask a vision-capable model for typed
values with provenance. For every open-access synthesis-route paper (S cards) this step renders the figures
whose captions describe a ferrite/martensite micrograph and asks the model for martensite fraction, island and
grain size, morphology and placement. Each value is marked "stated" (with a verbatim quote that must occur in
the paper text, else the value is downgraded to "estimated") or "estimated" (read from the image, e.g. with the
scale bar). The scale-free numbers (martensite fraction, island-to-grain size ratio) transfer to our native
pixel grid directly; absolute sizes need the paper's scale bar. Results are cached per paper.
"""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from . import fulltext

CAPTION = re.compile(r"^\s*(fig\.?|figure)\s*(\d+)", re.I)
MICRO = re.compile(r"martensit|ferrit|micrograph|microstructur|\bSEM\b|optical micro|LePera|nital|etched|"
                   r"dual[- ]phase|\bDP\s?\d{3}|\bRVE\b|synthetic|generated", re.I)
MAX_FIGURES = 4
MAX_SIDE_PX = 1568

VALUE = {"type": "object", "additionalProperties": False,
         "properties": {"value": {"type": ["number", "null"]},
                        "source": {"type": "string", "enum": ["stated", "estimated", "unknown"]},
                        "quote": {"type": "string"}},
         "required": ["value", "source", "quote"]}

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"figures": {"type": "array", "maxItems": MAX_FIGURES, "items": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "file": {"type": "string"},
            "figure": {"type": "string"},
            "shows": {"type": "string", "enum": ["real_micrograph", "synthetic_microstructure", "comparison", "other"]},
            "material": {"type": "string"},
            "imaging": {"type": "string"},
            "martensite_bright": {"type": ["boolean", "null"]},
            "martensite_fraction": VALUE,
            "island_size_um": VALUE,
            "grain_size_um": VALUE,
            "island_to_grain_ratio": VALUE,
            "morphology": {"type": "string", "enum": ["islands", "bands", "network", "fibrous", "blocky", "mixed", "unclear"]},
            "placement": {"type": "string", "enum": ["boundary", "triple_junction", "intragranular", "banded", "mixed", "unclear"]},
            "resemblance_to_dp800": {"type": "string", "enum": ["high", "medium", "low"]},
            "notes": {"type": "string"}},
        "required": ["file", "figure", "shows", "martensite_fraction", "island_size_um", "grain_size_um",
                     "island_to_grain_ratio", "morphology", "placement", "resemblance_to_dp800", "notes"]}}},
    "required": ["figures"],
}


def prompt(title: str, figs: list[dict], reference: dict) -> str:
    listing = "\n".join(f"- {f['file']} (page {f['page']}): caption: {f['caption'][:600]}" for f in figs)
    return f"""Read each image file listed below with the Read tool. They are figures cropped from the paper
"{title}". For each figure that shows a ferrite/martensite (dual-phase) microstructure, real or synthetic,
report the values below. Our own data are Nital-etched SEM micrographs of DP800 steel with bright martensite
islands in darker ferrite; our measured reference (native pixels): {json.dumps(reference)}.
Values:
- martensite_fraction (0 to 1), island_size_um and grain_size_um (typical equivalent diameter, micrometres),
  island_to_grain_ratio (typical martensite island size divided by ferrite grain size; scale-free).
- For each value set source "stated" only if the caption or the paper states it, and copy the exact words
  (5 to 30 words, no ellipsis) into quote; set source "estimated" if you read it from the image (use the scale
  bar for micrometres and say so in quote); otherwise value null and source "unknown".
- morphology and placement of the martensite, whether martensite is bright, and how closely the figure
  resembles our DP800 SEM images.
Report only what the figures and captions support. Skip figures that are plots or schematics (shows "other").
Figures:
{listing}
Return JSON {{"figures": [...]}} with one entry per micrograph figure, file being the file name."""


def _crop_figures(pdf: bytes, out: Path) -> list[dict]:
    """Render micrograph figures (image area above a matching caption, plus the caption) to PNG files."""
    import pymupdf
    figs = []
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        for pno, page in enumerate(doc):
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            images = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info() if i.get("bbox")]
            images = [r for r in images if r.width > 80 and r.height > 80]
            for b in blocks:
                text = " ".join(b[4].split())
                if not CAPTION.match(text) or not MICRO.search(text):
                    continue
                cap = pymupdf.Rect(b[:4])
                above = [r for r in images if r.y1 <= cap.y0 + 8 and cap.y0 - r.y1 < page.rect.height * 0.6
                         and min(r.x1, cap.x1) - max(r.x0, cap.x0) > -20]
                if above:
                    clip = pymupdf.Rect(cap)
                    for r in above:
                        clip |= r
                else:
                    clip = page.rect  # vector figure or unknown layout: whole page
                zoom = min(3.0, MAX_SIDE_PX / max(clip.width, clip.height, 1))
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip & page.rect)
                name = f"p{pno + 1}_{len(figs) + 1}.png"
                pix.save(str(out / name))
                figs.append({"path": str(out / name), "page": pno + 1, "caption": text})
                if len(figs) >= MAX_FIGURES:
                    return figs
    return figs


def _verify(entries: list[dict], pages: dict[int, str]) -> list[dict]:
    """A "stated" value keeps that label only if its quote occurs in the paper text."""
    norm = " ".join(fulltext._norm(t) for t in pages.values())
    for e in entries:
        for key in ("martensite_fraction", "island_size_um", "grain_size_um", "island_to_grain_ratio"):
            v = e.get(key)
            if isinstance(v, dict) and v.get("source") == "stated":
                q = fulltext._norm(str(v.get("quote", "")))
                v["verified"] = len(q) >= 12 and q in norm
                if not v["verified"]:
                    v["source"] = "estimated"
    return entries


def read_card(call, llm, a, it, card: dict, cache: Path) -> dict:
    path = cache / f"{fulltext.card_key(card)}.json"
    if path.exists():
        return json.loads(path.read_text())
    pdf, url, how = fulltext.fetch_pdf(card)
    out = {"paper": card.get("title"), "pdf_url": url, "source": how, "figures": []}
    if not pdf or not pdf.startswith(b"%PDF"):
        out["status"] = "no open-access full text" if not url else "PDF download failed"
    else:
        with tempfile.TemporaryDirectory() as tmp:
            figs = _crop_figures(pdf, Path(tmp))
            if not figs:
                out["status"] = "no micrograph figure found"
            else:
                for i, f in enumerate(figs):
                    f["file"] = f"figure{i + 1}.png"  # name of the copy that the model reads
                r = call(llm, a, it, "figures", prompt(card.get("title", ""), figs, a.get("synthetic_reference", {})),
                         SCHEMA, images=[f["path"] for f in figs])
                pages = fulltext.read_pages(pdf)
                by_file = {f["file"]: f for f in figs}
                entries = [dict(e, page=by_file.get(e.get("file"), {}).get("page"),
                                caption=by_file.get(e.get("file"), {}).get("caption", "")[:300])
                           for e in (r.data or {}).get("figures", []) if e.get("shows") != "other"]
                out["figures"] = _verify(entries, pages)
                out["status"] = "read"
    if out["status"] != "PDF download failed":  # a failed download is retried at the next route refresh
        cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1))
    return out


def summary(figures: list[dict]) -> dict:
    """Compact view for prompts: one row per figure with value, source and page."""
    rows = []
    for e in figures:
        row = {k: e.get(k) for k in ("figure", "page", "shows", "material", "morphology", "placement",
                                     "martensite_bright", "resemblance_to_dp800")}
        for key in ("martensite_fraction", "island_size_um", "grain_size_um", "island_to_grain_ratio"):
            v = e.get(key) or {}
            if v.get("value") is not None:
                row[key] = {"value": v["value"], "source": v.get("source"), **({"quote": v["quote"]} if v.get("quote") else {})}
        rows.append(row)
    return {"figures": rows}


def enrich(call, llm, a, it, cards: list[dict], fatal=()) -> list[dict]:
    """Attach figure measurements to the first figure_max_papers route cards. Failures never stop a round."""
    cache = Path(a.get("figure_cache", "literature_cache/figure_cards"))
    for card in cards[: int(a.get("figure_max_papers", 3))]:
        try:
            got = read_card(call, llm, a, it, card, cache)
        except fatal as e:
            if "budget" in str(e):
                raise
            print(f"Figures skipped for {card.get('title', '')[:60]}: {e}")
            continue
        except Exception as e:  # unreadable paper: skip it, the round continues
            print(f"Figures skipped for {card.get('title', '')[:60]}: {e}")
            continue
        card["figure_status"] = got.get("status")
        if got.get("figures"):
            card["figure_data"] = summary(got["figures"])["figures"]
    return cards
