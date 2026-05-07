#!/usr/bin/env python3
"""
vv_isolate.py  —  Isolated element cutouts on container backdrop

For every detected blob and text zone, crops the exact pixel region from
the content image and composites it onto a backdrop that matches the
container's background color.  Produces one PNG per element plus a
summary contact sheet.

Usage:
  python vv_isolate.py <template.png> <content.png> [output_dir] [filter]

  filter — optional element id substring to isolate a single element,
           e.g. "R4.B02"  (case-insensitive)

Examples:
  python vv_isolate.py                        # all elements
  python vv_isolate.py - - - R4.B02           # just R4.B02
"""
from __future__ import annotations
import sys, re, colorsys
from collections import defaultdict
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageEnhance

import importlib.util as _ilu
_s = _ilu.spec_from_file_location("shared", Path(__file__).with_name("vv_engine.py"))
shared = _ilu.module_from_spec(_s); _s.loader.exec_module(shared)

# ── CLI ────────────────────────────────────────────────────────────────────────
_tpl = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "-" else None
_cnt = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
_out = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
_flt = sys.argv[4] if len(sys.argv) > 4 else None   # e.g. "R4.B02"

TEMPLATE = Path(_tpl) if _tpl else Path("/Users/nes/Desktop/MORNE Template.png")
CONTENT  = Path(_cnt) if _cnt else Path("/Users/nes/Desktop/MORNE.png")
OUT      = Path(_out) if _out else Path(__file__).parent / "out_vv_isolate"
FILTER   = _flt.upper() if _flt else None

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "elements").mkdir(exist_ok=True)

# ── Detection settings ─────────────────────────────────────────────────────────
DIFF_THR      = 10
TEXT_DIFF_THR = 20
MIN_AREA      = 40
MORPH_CLOSE_W = 6
TEXT_PAD      = 4
ROW_Y_TOL     = 10
SNAP_TOL      = 4

# ── Isolation presentation ─────────────────────────────────────────────────────
BACKDROP_PAD = 32      # padding around element on backdrop (px)
MIN_BACKDROP = 120     # minimum backdrop dimension (px)

# ── Contact sheet layout ───────────────────────────────────────────────────────
SHEET_COLS    = 5
SHEET_CELL_W  = 360
SHEET_CELL_H  = 240
SHEET_GUTTER  = 12
SHEET_MARGIN  = 36
SHEET_BG      = (14, 14, 14)
LABEL_H       = 44

# ── OCR ───────────────────────────────────────────────────────────────────────
try:
    import pytesseract
    _OCR = True
except ImportError:
    _OCR = False

TESS_PSM=11; TESS_UPSCALE=3.0; MIN_WORD_CONF=50
MIN_LINE_H=11; MAX_LINE_H=28; MIN_ALPHA_LEN=3
BG_LUM_INVERT=140; CONTRAST_BOOST=1.8

print(f"\nBlob Isolate  |  {TEMPLATE.name}  +  {CONTENT.name}")
if FILTER: print(f"  Filter : {FILTER}")
print("=" * 62)


# ─────────────────────────────────────────────────────────────────────────────
# Detection (identical settings to vv_layout.py)
# ─────────────────────────────────────────────────────────────────────────────
img_t, arr_t, regions = shared.detect_regions(TEMPLATE)
img_c  = Image.open(CONTENT).convert("RGB")
arr_c  = np.array(img_c)

global_diff = np.abs(arr_c.astype(int) - arr_t.astype(int)).max(axis=2).astype(np.uint8)
global_mask = (global_diff > DIFF_THR).astype(np.uint8) * 255

_text_mask = (global_diff > TEXT_DIFF_THR).astype(float)
for r in regions:
    x, y, w, h = r["x"], r["y"], r["w"], r["h"]
    lm = _text_mask[y:y+h, x:x+w]
    cr = np.where(lm.mean(axis=1) >= 0.02)[0]
    cc = np.where(lm.mean(axis=0) >= 0.02)[0]
    if len(cr) and len(cc):
        r["cbx"] = x+int(cc[0]); r["cby"] = y+int(cr[0])
        r["cbw"] = int(cc[-1]-cc[0]+1); r["cbh"] = int(cr[-1]-cr[0]+1)
    else:
        r["cbx"], r["cby"], r["cbw"], r["cbh"] = x, y, w, h

# ── Text detection ─────────────────────────────────────────────────────────────
def _preprocess_for_ocr(crop_pil, bg_lum):
    crop_l = crop_pil.convert("L")
    if bg_lum < BG_LUM_INVERT:
        arr_l = np.array(crop_l)
        return Image.fromarray(cv2.adaptiveThreshold(
            arr_l, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 61, 15))
    return ImageEnhance.Contrast(crop_l).enhance(CONTRAST_BOOST)

def detect_text_zones(container):
    if not _OCR: return []
    cbx, cby, cbw, cbh = container["cbx"], container["cby"], container["cbw"], container["cbh"]
    r_med, g_med, b_med = container["median_rgb"]
    bg_lum = 0.299*r_med + 0.587*g_med + 0.114*b_med
    all_words = []
    mid = cbw // 2
    tiles = ([(0, cbw)] if bg_lum >= BG_LUM_INVERT
             else [(0, cbw), (mid-20, cbw-(mid-20))])
    for tile_idx, (hx0, hw) in enumerate(tiles):
        hx0 = max(0, hx0); hx1 = min(cbw, hx0+hw)
        half_crop = img_c.crop((cbx+hx0, cby, cbx+hx1, cby+cbh))
        crop_up   = half_crop.resize(
            (round((hx1-hx0)*TESS_UPSCALE), round(cbh*TESS_UPSCALE)), Image.LANCZOS)
        preprocessed = _preprocess_for_ocr(crop_up, bg_lum)
        raw = pytesseract.image_to_data(preprocessed, config=f"--psm {TESS_PSM} --oem 3",
                                        output_type=pytesseract.Output.DICT)
        for i, txt in enumerate(raw["text"]):
            txt = str(txt).strip(); conf = int(raw["conf"][i])
            if not txt or conf < MIN_WORD_CONF: continue
            all_words.append({
                "text": txt, "conf": conf,
                "x": round(raw["left"][i]/TESS_UPSCALE)+cbx+hx0,
                "y": round(raw["top"][i]/TESS_UPSCALE)+cby,
                "w": round(raw["width"][i]/TESS_UPSCALE),
                "h": round(raw["height"][i]/TESS_UPSCALE),
                "key": (tile_idx, raw["block_num"][i], raw["par_num"][i], raw["line_num"][i]),
            })
    lines: dict = {}
    for w in all_words:
        k = w["key"]
        if k not in lines: lines[k] = {"words":[], "boxes":[], "confs":[]}
        lines[k]["words"].append(w["text"])
        lines[k]["boxes"].append((w["x"],w["y"],w["w"],w["h"]))
        lines[k]["confs"].append(w["conf"])
    detections = []; seen = []
    for ln in lines.values():
        wbs = ln["boxes"]
        x1=min(b[0] for b in wbs); y1=min(b[1] for b in wbs)
        x2=max(b[0]+b[2] for b in wbs); y2=max(b[1]+b[3] for b in wbs)
        bw, bh = x2-x1, y2-y1
        if bh < MIN_LINE_H or bh > MAX_LINE_H: continue
        txt = " ".join(ln["words"])
        if len(re.sub(r'[^A-Za-z0-9]','',txt)) < MIN_ALPHA_LEN: continue
        cx, cy = (x1+x2)/2, (y1+y2)/2
        if any(abs(cx-sc[0])<bw*0.5 and abs(cy-sc[1])<bh for sc in seen): continue
        seen.append((cx, cy))
        detections.append({"x":x1,"y":y1,"w":bw,"h":bh,"text":txt,
                           "conf":round(sum(ln["confs"])/len(ln["confs"]),1),
                           "kind":"text"})
    detections.sort(key=lambda d: (d["y"], d["x"]))
    return detections

# ── Blob detection ─────────────────────────────────────────────────────────────
all_text_zones:  dict[str, list] = {}
blobs_by_region: dict[str, list] = {}
blob_mask = global_mask.copy()

for r in regions:
    tzones = detect_text_zones(r)
    all_text_zones[r["id"]] = tzones
    for tz in tzones:
        y0=max(0,tz["y"]-TEXT_PAD); y1=min(blob_mask.shape[0],tz["y"]+tz["h"]+TEXT_PAD)
        x0=max(0,tz["x"]-TEXT_PAD); x1=min(blob_mask.shape[1],tz["x"]+tz["w"]+TEXT_PAD)
        blob_mask[y0:y1, x0:x1] = 0

for r in regions:
    rx, ry, rw, rh = r["x"], r["y"], r["w"], r["h"]
    region_mask = blob_mask[ry:ry+rh, rx:rx+rw].copy()
    if MORPH_CLOSE_W > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (MORPH_CLOSE_W, 1))
        region_mask = cv2.morphologyEx(region_mask, cv2.MORPH_CLOSE, k)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(region_mask, connectivity=8)
    blobs = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_AREA: continue
        bx=int(stats[i,cv2.CC_STAT_LEFT]); by=int(stats[i,cv2.CC_STAT_TOP])
        bw=int(stats[i,cv2.CC_STAT_WIDTH]); bh=int(stats[i,cv2.CC_STAT_HEIGHT])
        blobs.append({
            "elem_id":   f"{r['id']}.B{len(blobs)+1:02d}",
            "region_id": r["id"],
            "x": rx+bx, "y": ry+by, "w": bw, "h": bh,
            "area": area, "kind": "blob",
        })
    blobs.sort(key=lambda b: (b["y"], b["x"]))
    blobs_by_region[r["id"]] = blobs

# ── Row grouping ───────────────────────────────────────────────────────────────
def _row_groups(elements, tol=ROW_Y_TOL):
    n = len(elements)
    if n == 0: return []
    parent = list(range(n))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(i, j):
        pi, pj = find(i), find(j)
        if pi != pj: parent[pi] = pj
    for i in range(n):
        for j in range(i+1, n):
            ei, ej = elements[i], elements[j]
            top = max(ei["y"], ej["y"]); bot = min(ei["y"]+ei["h"], ej["y"]+ej["h"])
            if bot >= top - tol: union(i, j)
    rows: dict = {}
    for i, e in enumerate(elements): rows.setdefault(find(i), []).append(e)
    sorted_rows = sorted(rows.values(), key=lambda r: min(e["y"] for e in r))
    for row in sorted_rows: row.sort(key=lambda e: e["x"])
    return sorted_rows

type_groups: list[dict] = []
for r in regions:
    all_elements = blobs_by_region[r["id"]] + all_text_zones[r["id"]]
    rows = _row_groups(all_elements)
    for row_idx, row in enumerate(rows, 1):
        tg_id = f"{r['id']}.ROW{row_idx:02d}"
        for e in row: e["tg_id"] = tg_id; e.setdefault("region_id", r["id"])
        type_groups.append({"tg_id": tg_id, "region_id": r["id"], "elements": row})

# ── Snapping ───────────────────────────────────────────────────────────────────
def group_snap(values, tol):
    groups = []
    for v in sorted(set(values)):
        for g in groups:
            if abs(v - max(g)) <= tol: g.append(v); break
        else: groups.append([v])
    return {v: max(g) for g in groups for v in g}

def group_snap_min(values, tol):
    groups = []
    for v in sorted(set(values)):
        for g in groups:
            if abs(v - max(g)) <= tol: g.append(v); break
        else: groups.append([v])
    return {v: min(g) for g in groups for v in g}

all_elements = [e for g in type_groups for e in g["elements"]]

for g in type_groups:  # Pass 1: H
    snap = group_snap([e["h"] for e in g["elements"]], SNAP_TOL)
    for e in g["elements"]: e["h"] = snap[e["h"]]
for g in type_groups:  # Pass 2: Y
    snap = group_snap_min([e["y"] for e in g["elements"]], SNAP_TOL)
    for e in g["elements"]: e["y"] = snap[e["y"]]
x_snap = group_snap_min([e["x"] for e in all_elements], SNAP_TOL)  # Pass 3: X
for e in all_elements: e["x"] = x_snap[e["x"]]
col_widths: dict = defaultdict(list)
for e in all_elements: col_widths[e["x"]].append(e["w"])
col_w_snap = {sx: group_snap(ws, SNAP_TOL) for sx, ws in col_widths.items()}
for e in all_elements: e["w"] = col_w_snap[e["x"]][e["w"]]  # Pass 4: W

# Region lookup
region_by_id = {r["id"]: r for r in regions}

total_blobs = sum(1 for e in all_elements if e["kind"]=="blob")
total_text  = sum(1 for e in all_elements if e["kind"]=="text")
print(f"  {total_blobs} blobs + {total_text} text zones  ·  {len(type_groups)} row groups")


# ─────────────────────────────────────────────────────────────────────────────
# Aspect-ratio snapping
# ─────────────────────────────────────────────────────────────────────────────
ASPECT_RATIOS = [
    (1,  1),
    (9,  16),
    (16, 9),
    (3,  4),
    (4,  3),
    (3,  2),
    (2,  3),
    (5,  4),
    (4,  5),
    (21, 9),
    (4,  1),
    (1,  4),
    (8,  1),
    (1,  8),
]

def snap_aspect_ratio(w: int, h: int) -> tuple[int, int]:
    """Return the (W, H) ratio pair from ASPECT_RATIOS closest to w/h."""
    actual = w / h
    return min(ASPECT_RATIOS, key=lambda r: abs(r[0] / r[1] - actual))

def backdrop_for_ratio(elem_w: int, elem_h: int,
                        ratio_w: int, ratio_h: int,
                        pad: int) -> tuple[int, int]:
    """
    Smallest backdrop that:
      - has the exact W:H aspect ratio
      - leaves at least `pad` pixels on every side of the element
    """
    target    = ratio_w / ratio_h
    min_bd_w  = elem_w + pad * 2
    min_bd_h  = elem_h + pad * 2

    # Try anchoring on width first
    bd_w = min_bd_w
    bd_h = round(bd_w / target)
    if bd_h >= min_bd_h:
        return bd_w, bd_h

    # Anchor on height instead
    bd_h = min_bd_h
    bd_w = round(bd_h * target)
    return bd_w, bd_h


# ─────────────────────────────────────────────────────────────────────────────
# Isolation: cut element from content image, place on container backdrop
# ─────────────────────────────────────────────────────────────────────────────
def isolate_element(elem, region) -> tuple[Image.Image, tuple[int,int]]:
    """
    Crops the element from the content image (at its snapped bbox) and pastes
    it onto a solid backdrop matching the container's background color.
    The backdrop is sized to the nearest standard aspect ratio that still
    accommodates the element with BACKDROP_PAD on all sides.

    Returns (composite PIL image, (ratio_w, ratio_h)).
    """
    x, y, w, h = elem["x"], elem["y"], elem["w"], elem["h"]

    # Clamp to image bounds
    iw, ih = img_c.size
    x0 = max(0, x); y0 = max(0, y)
    x1 = min(iw, x+w); y1 = min(ih, y+h)

    crop = img_c.crop((x0, y0, x1, y1))
    cw, ch = crop.size

    # Pick nearest standard aspect ratio
    ratio = snap_aspect_ratio(cw, ch)
    bd_w, bd_h = backdrop_for_ratio(cw, ch, ratio[0], ratio[1], BACKDROP_PAD)
    bd_w = max(bd_w, MIN_BACKDROP)
    bd_h = max(bd_h, MIN_BACKDROP)

    # Backdrop color = container background
    bg_col = region["median_rgb"]
    backdrop = Image.new("RGB", (bd_w, bd_h), bg_col)

    # Paste element centered
    paste_x = (bd_w - cw) // 2
    paste_y = (bd_h - ch) // 2
    backdrop.paste(crop, (paste_x, paste_y))

    return backdrop, ratio

def elem_label(elem) -> str:
    if elem["kind"] == "blob":
        return elem.get("elem_id", "BLOB")
    return f"{elem['region_id']}.TEXT  \"{elem.get('text','')}\" "

def safe_filename(elem) -> str:
    if elem["kind"] == "blob":
        return elem["elem_id"].replace(".", "_") + ".png"
    txt = re.sub(r'[^A-Za-z0-9]+', '_', elem.get("text","TEXT"))[:20]
    return f"{elem['region_id']}_TEXT_{txt}.png".replace(".", "_")


# ─────────────────────────────────────────────────────────────────────────────
# Filter and process
# ─────────────────────────────────────────────────────────────────────────────
targets = []
for e in all_elements:
    label = elem_label(e)
    if FILTER and FILTER not in label.upper(): continue
    targets.append(e)

if not targets:
    print(f"  No elements match filter '{FILTER}'")
    sys.exit(0)

print(f"  Isolating {len(targets)} element(s)…")

isolated: list[tuple] = []   # (elem, image, path, ratio)
for e in targets:
    r = region_by_id[e["region_id"]]
    iso, ratio = isolate_element(e, r)
    fname = safe_filename(e)
    fpath = OUT / "elements" / fname
    iso.save(fpath)
    isolated.append((e, iso, fpath, ratio))
    label     = elem_label(e)
    ratio_str = f"{ratio[0]}:{ratio[1]}"
    bd_w, bd_h = iso.size
    print(f"    {label:<32}  {e['w']}×{e['h']}px  → {ratio_str}  ({bd_w}×{bd_h})  {fpath.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Contact sheet (all isolated elements in a grid)
# ─────────────────────────────────────────────────────────────────────────────
if len(isolated) > 1:
    n = len(isolated)
    cols = min(SHEET_COLS, n)
    rows = (n + cols - 1) // cols
    cell_h_full = SHEET_CELL_H + LABEL_H
    sheet_w = SHEET_MARGIN*2 + cols*SHEET_CELL_W + (cols-1)*SHEET_GUTTER
    sheet_h = SHEET_MARGIN*2 + rows*cell_h_full + (rows-1)*SHEET_GUTTER + 60

    sheet = Image.new("RGB", (sheet_w, sheet_h), SHEET_BG)
    sd = ImageDraw.Draw(sheet)

    try:
        font_sm = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 11)
        font_xs = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 9)
    except Exception:
        font_sm = ImageFont.load_default()
        font_xs = font_sm

    # Title
    sd.text((SHEET_MARGIN, 16),
            f"BLOB ISOLATE  ·  {TEMPLATE.name}  ·  {len(isolated)} element(s)",
            fill=(160,160,160), font=font_sm)

    for i, (e, iso, _, ratio) in enumerate(isolated):
        col_i = i % cols
        row_i = i // cols
        cx = SHEET_MARGIN + col_i*(SHEET_CELL_W + SHEET_GUTTER)
        cy = SHEET_MARGIN + 40 + row_i*(cell_h_full + SHEET_GUTTER)

        # Thumbnail
        thumb = iso.copy()
        thumb.thumbnail((SHEET_CELL_W, SHEET_CELL_H), Image.LANCZOS)
        tw, th = thumb.size
        px = cx + (SHEET_CELL_W-tw)//2
        py = cy + (SHEET_CELL_H-th)//2
        # Cell backdrop
        sd.rectangle([cx, cy, cx+SHEET_CELL_W, cy+SHEET_CELL_H], fill=(22,22,22))
        sheet.paste(thumb, (px, py))
        sd.rectangle([cx, cy, cx+SHEET_CELL_W, cy+SHEET_CELL_H], outline=(50,50,50), width=1)

        # Label area below cell
        lx = cx; ly = cy + SHEET_CELL_H + 4
        r = region_by_id[e["region_id"]]
        bg_hex = "#%02x%02x%02x" % r["median_rgb"]
        bd_w, bd_h = iso.size
        ratio_str = f"{ratio[0]}:{ratio[1]}"
        line1 = elem_label(e).strip()
        if len(line1) > 36: line1 = line1[:33]+"…"
        line1 = f"{line1}  [{ratio_str}]"
        line2 = f"{e['w']}×{e['h']}px  ·  bd={bd_w}×{bd_h}  ·  bg={bg_hex}"
        sd.text((lx, ly),    line1, fill=(200,200,200), font=font_sm)
        sd.text((lx, ly+16), line2, fill=(100,100,100), font=font_xs)

    sheet_path = OUT / "ISOLATE_SHEET.png"
    sheet.save(sheet_path, optimize=True)
    print(f"\n  → {sheet_path}  (contact sheet, {n} elements)")
elif len(isolated) == 1:
    # Single element: save a copy at the top level too for easy access
    e, iso, fpath, ratio = isolated[0]
    top_path = OUT / safe_filename(e)
    iso.save(top_path)
    print(f"\n  → {top_path}  (single-element output)")

print(f"\nDone.  {len(isolated)} element(s) isolated → {OUT / 'elements'}")
