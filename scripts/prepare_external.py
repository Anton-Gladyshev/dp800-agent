"""Make fetched external datasets trainable and describe them for the agent. Runs in the training container.

- Polygon annotation tables (CSV with an image column and a polygon column) become 0/1 mask images
  in derived/<table>/{images,masks}; images are symlinks, masks are filled polygons (1 = annotated object).
- Colour (RGB) label images become integer masks in derived/<dir>_ids, with the colour palette recorded.
- Every image folder gets a short mask-value summary, so the agent can tell images from label maps.

Usage: python -m scripts.prepare_external --log fetch_log.json   (prints the updated JSON log line)
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

from scripts.find_data import IMAGE_EXT, inventory

DERIVED = "derived"
IMAGE_COLS = ("image_url", "image", "filename", "file", "image_name", "img")
POLY_COLS = ("polygon", "polygons", "points", "segmentation", "contour")


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", text)[:80]


def _images_by_name(folder: Path) -> dict[str, Path]:
    found = {}
    for d, _, files in os.walk(folder):
        if f"/{DERIVED}" in d.replace("\\", "/"):
            continue
        for f in files:
            if f.lower().endswith(IMAGE_EXT):
                p = Path(d) / f
                # Prefer PNG over TIFF copies of the same image.
                for key in (f, Path(f).stem):
                    if key not in found or p.suffix.lower() == ".png":
                        found[key] = p
    return found


def _polygon_tables(folder: Path):
    for p in sorted(folder.rglob("*.csv")):
        if DERIVED in p.parts:
            continue
        with p.open(newline="", encoding="utf-8", errors="replace") as fh:
            head = fh.readline()
        delim = ";" if head.count(";") > head.count(",") else ","
        cols = [c.strip().lower() for c in head.strip().split(delim)]
        icol = next((c for c in IMAGE_COLS if c in cols), None)
        pcol = next((c for c in POLY_COLS if c in cols), None)
        if icol and pcol:
            yield p, delim, icol, pcol


def rasterize(folder: Path, max_images: int = 3000) -> list[dict]:
    notes = []
    names = None
    for table, delim, icol, pcol in _polygon_tables(folder):
        out = folder / DERIVED / _slug(table.stem)
        if (out / ".done").exists():
            notes.append(json.loads((out / ".done").read_text()))
            continue
        names = names or _images_by_name(folder)
        polys: dict[str, list] = {}
        csv.field_size_limit(1 << 28)
        with table.open(newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh, delimiter=delim):
                row = {k.strip().lower(): v for k, v in row.items() if k}
                try:
                    pts = ast.literal_eval(row[pcol])
                except (ValueError, SyntaxError, KeyError):
                    continue
                if pts and isinstance(pts[0], (int, float)):
                    pts = list(zip(pts[0::2], pts[1::2]))
                if len(pts) >= 3:
                    polys.setdefault(Path(row[icol]).name, []).append(np.array(pts, np.float64).round().astype(np.int32))
        written = 0
        for name, shapes in sorted(polys.items())[:max_images]:
            src = names.get(name) or names.get(Path(name).stem)
            if src is None:
                continue
            img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            mask = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(mask, shapes, 1)
            (out / "images").mkdir(parents=True, exist_ok=True)
            (out / "masks").mkdir(parents=True, exist_ok=True)
            link = out / "images" / src.name
            if not link.exists():
                os.symlink(os.path.relpath(src, link.parent), link)
            cv2.imwrite(str(out / "masks" / (src.stem + ".png")), mask)
            written += 1
        if written:
            note = {"dir": f"{DERIVED}/{_slug(table.stem)}", "source": table.relative_to(folder).as_posix(),
                    "pairs": written, "mask_values": {"0": "not annotated (background or unlabelled)",
                                                      "1": "inside an annotated polygon"}}
            (out / ".done").write_text(json.dumps(note))
            notes.append(note)
    return notes


def _summary(directory: Path, files: list[str]) -> dict:
    vals, chans = set(), set()
    for f in files[:3]:
        im = cv2.imread(str(directory / f), cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        chans.add(1 if im.ndim == 2 else im.shape[2])
        flat = im.reshape(-1, 1 if im.ndim == 2 else im.shape[2])[::7]
        u = np.unique(flat, axis=0)
        if len(u) > 32:
            return {"channels": sorted(chans), "kind": "image (many intensities)"}
        vals |= {tuple(int(x) for x in row) if len(row) > 1 else int(row[0]) for row in u}
    if not vals:
        return {}
    kind = "integer label mask" if all(isinstance(v, int) for v in vals) else "colour label mask"
    return {"channels": sorted(chans), "kind": kind, "values": sorted(vals, key=str)[:32]}


def colour_to_ids(folder: Path, rel: str, files: list[str]) -> dict | None:
    src = folder / rel
    out = folder / DERIVED / (_slug(rel.replace("/", "_")) + "_ids")
    done = out / ".done"
    if done.exists():
        return json.loads(done.read_text())
    palette = {}
    for f in files:
        im = cv2.imread(str(src / f), cv2.IMREAD_COLOR)
        if im is None:
            continue
        colours, inverse = np.unique(im.reshape(-1, 3), axis=0, return_inverse=True)
        ids = np.zeros(len(colours), np.uint8)
        for i, c in enumerate(colours):
            key = "#%02x%02x%02x" % (int(c[2]), int(c[1]), int(c[0]))
            if key not in palette:
                if len(palette) >= 250:
                    return None
                palette[key] = len(palette)
            ids[i] = palette[key]
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / (Path(f).stem + ".png")), ids[inverse.ravel()].reshape(im.shape[:2]))
    note = {"dir": out.relative_to(folder).as_posix(), "source": rel, "palette": palette,
            "mask_values": {str(v): k for k, v in palette.items()}}
    done.write_text(json.dumps(note))
    return note


def describe(folder: Path, limit: int = 60) -> list[dict]:
    notes = {n["dir"]: n for n in rasterize(folder)}
    rows = inventory(folder, limit=limit * 2)
    for row in list(rows):
        d = folder / row["dir"]
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMAGE_EXT))
        row.update(_summary(d, files))
        if row.get("kind") == "colour label mask" and not row["dir"].startswith(DERIVED):
            n = colour_to_ids(folder, row["dir"], files)
            if n:
                notes[n["dir"]] = n
    rows = inventory(folder, limit=limit * 2) if notes else rows
    for row in rows:
        d = folder / row["dir"]
        if "kind" not in row:
            row.update(_summary(d, sorted(f for f in os.listdir(d) if f.lower().endswith(IMAGE_EXT))))
        parent = row["dir"].rsplit("/", 1)[0]
        n = notes.get(row["dir"]) or notes.get(parent)
        if n:
            row["derived"] = {k: v for k, v in n.items() if k != "dir"}
    rows.sort(key=lambda r: (not r["dir"].startswith(DERIVED), r["dir"]))  # ready-made pairs first
    return rows[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    log = json.loads(Path(ap.parse_args().log).read_text())
    for entry in log:
        if entry.get("status") in ("downloaded", "already present") and "inventory" in entry:
            try:
                entry["inventory"] = describe(Path(entry["dest"]))
            except Exception as exc:  # never lose the verified fetch because a description failed
                entry["inventory_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    print(json.dumps(log))


if __name__ == "__main__":
    main()
