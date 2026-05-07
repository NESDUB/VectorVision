#!/usr/bin/env python3
"""
vv_layout.py  —  Stage 3: HTML Emission Probe

Full pipeline in one script:
  1. Blob + text detection (same settings as vv_detect.py)
  2. Within-container row grouping (same as vv_group.py)
  3. Four-pass positional snapping (same as vv_snap.py)
  4. HTML emission — container divs with absolutely-positioned sub-elements

Output:
  out_vv_layout/reconstruction.html   — open in browser to verify layout
  out_vv_layout/snap_report.txt       — column grid + per-element deltas

Usage:
  python vv_layout.py <template.png> <content.png> [output_dir]
"""
from __future__ import annotations
import sys, re, colorsys, math
from collections import defaultdict
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageEnhance

import importlib.util as _ilu
_s = _ilu.spec_from_file_location("shared", Path(__file__).with_name("vv_engine.py"))
shared = _ilu.module_from_spec(_s); _s.loader.exec_module(shared)

TEMPLATE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/Users/nes/Desktop/MORNE Template.png")
CONTENT  = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/Users/nes/Desktop/MORNE.png")
OUT      = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).parent / "out_vv_layout"
OUT.mkdir(parents=True, exist_ok=True)

# ── Detection settings (must match vv_detect.py exactly) ─────────────────────
DIFF_THR      = 10
TEXT_DIFF_THR = 20
MIN_AREA      = 40
MORPH_CLOSE_W = 6
MASK_DILATE   = 0
TEXT_PAD      = 4

# ── Stage 1: row grouping ──────────────────────────────────────────────────────
ROW_Y_TOL = 10

# ── Stage 2: snapping ─────────────────────────────────────────────────────────
SNAP_TOL = 4

# ── OCR ───────────────────────────────────────────────────────────────────────
try:
    import pytesseract
    _OCR = True
except ImportError:
    _OCR = False

TESS_PSM       = 11
TESS_UPSCALE   = 3.0
MIN_WORD_CONF  = 50
MIN_LINE_H     = 11
MAX_LINE_H     = 28
MIN_ALPHA_LEN  = 3
BG_LUM_INVERT  = 140
CONTRAST_BOOST = 1.8

print(f"\nBlob HTML Probe  |  {TEMPLATE.name}  +  {CONTENT.name}")
print("=" * 62)

# ─────────────────────────────────────────────────────────────────────────────
# Load images + container detection
# ─────────────────────────────────────────────────────────────────────────────
img_t, arr_t, regions = shared.detect_regions(TEMPLATE)
img_c  = Image.open(CONTENT).convert("RGB")
arr_c  = np.array(img_c)
src_w, src_h = img_c.size

# Corner radii + snapped container dimensions
for r in regions:
    r["corners"] = shared.classify_corners(arr_t, r)
    r["hex"] = "#%02x%02x%02x" % r["median_rgb"]

_, canonical_r = shared.measure_corner_radii(arr_t, regions)
snap_dims = shared.snap_dimensions(regions)
for r in regions:
    r["w_snapped"] = snap_dims["w_snap"].get(r["w"], r["w"])
    r["h_snapped"] = snap_dims["h_snap"].get(r["h"], r["h"])

# Diff masks
global_diff = np.abs(arr_c.astype(int) - arr_t.astype(int)).max(axis=2).astype(np.uint8)
global_mask = (global_diff > DIFF_THR).astype(np.uint8) * 255

# Content bbox per container (for OCR crop stability)
_text_mask = (global_diff > TEXT_DIFF_THR).astype(float)
for r in regions:
    x, y, w, h = r["x"], r["y"], r["w"], r["h"]
    lm = _text_mask[y:y+h, x:x+w]
    cr = np.where(lm.mean(axis=1) >= 0.02)[0]
    cc = np.where(lm.mean(axis=0) >= 0.02)[0]
    if len(cr) and len(cc):
        r["cbx"] = x + int(cc[0]); r["cby"] = y + int(cr[0])
        r["cbw"] = int(cc[-1]-cc[0]+1); r["cbh"] = int(cr[-1]-cr[0]+1)
    else:
        r["cbx"], r["cby"], r["cbw"], r["cbh"] = x, y, w, h

print(f"  {len(regions)} containers  ·  canonical_r={canonical_r}px")


# ─────────────────────────────────────────────────────────────────────────────
# Text detection
# ─────────────────────────────────────────────────────────────────────────────
def _preprocess_for_ocr(crop_pil, bg_lum):
    crop_l = crop_pil.convert("L")
    if bg_lum < BG_LUM_INVERT:
        arr_l = np.array(crop_l)
        return Image.fromarray(cv2.adaptiveThreshold(
            arr_l, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 61, 15))
    return ImageEnhance.Contrast(crop_l).enhance(CONTRAST_BOOST)

def detect_text_zones(container):
    if not _OCR:
        return []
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
        raw = pytesseract.image_to_data(preprocessed,
                                        config=f"--psm {TESS_PSM} --oem 3",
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
        if k not in lines: lines[k] = {"words": [], "boxes": [], "confs": []}
        lines[k]["words"].append(w["text"])
        lines[k]["boxes"].append((w["x"], w["y"], w["w"], w["h"]))
        lines[k]["confs"].append(w["conf"])
    detections = []; seen = []
    for ln in lines.values():
        wbs = ln["boxes"]
        x1=min(b[0] for b in wbs); y1=min(b[1] for b in wbs)
        x2=max(b[0]+b[2] for b in wbs); y2=max(b[1]+b[3] for b in wbs)
        bw, bh = x2-x1, y2-y1
        if bh < MIN_LINE_H or bh > MAX_LINE_H: continue
        txt = " ".join(ln["words"])
        if len(re.sub(r'[^A-Za-z0-9]', '', txt)) < MIN_ALPHA_LEN: continue
        cx, cy = (x1+x2)/2, (y1+y2)/2
        if any(abs(cx-sc[0]) < bw*0.5 and abs(cy-sc[1]) < bh for sc in seen): continue
        seen.append((cx, cy))
        detections.append({"x":x1,"y":y1,"w":bw,"h":bh,"text":txt,
                           "conf":round(sum(ln["confs"])/len(ln["confs"]),1),
                           "kind":"text"})
    detections.sort(key=lambda d: (d["y"], d["x"]))
    return detections


# ─────────────────────────────────────────────────────────────────────────────
# Blob detection
# ─────────────────────────────────────────────────────────────────────────────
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
    num, labels, stats, cents = cv2.connectedComponentsWithStats(region_mask, connectivity=8)
    blobs = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_AREA: continue
        bx=int(stats[i,cv2.CC_STAT_LEFT]); by=int(stats[i,cv2.CC_STAT_TOP])
        bw=int(stats[i,cv2.CC_STAT_WIDTH]); bh=int(stats[i,cv2.CC_STAT_HEIGHT])
        blob_pixels = arr_c[ry:ry+rh, rx:rx+rw][labels==i]
        med_rgb = tuple(int(v) for v in np.median(blob_pixels, axis=0))
        blobs.append({
            "elem_id":   f"{r['id']}.B{len(blobs)+1:02d}",
            "region_id": r["id"],
            "x": rx+bx, "y": ry+by, "w": bw, "h": bh,
            "area": area,
            "med_rgb": med_rgb,
            "kind": "blob",
        })
    blobs.sort(key=lambda b: (b["y"], b["x"]))
    blobs_by_region[r["id"]] = blobs

total_blobs = sum(len(v) for v in blobs_by_region.values())
total_text  = sum(len(v) for v in all_text_zones.values())
print(f"  {total_blobs} blobs + {total_text} text zones")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: Within-container row grouping
# ─────────────────────────────────────────────────────────────────────────────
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
            top = max(ei["y"], ej["y"])
            bot = min(ei["y"]+ei["h"], ej["y"]+ej["h"])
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
        type_groups.append({
            "tg_id": tg_id,
            "region_id": r["id"],
            "elements": row,
        })

print(f"  {len(type_groups)} row groups at ROW_Y_TOL={ROW_Y_TOL}px")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: Four-pass positional snapping
# ─────────────────────────────────────────────────────────────────────────────
def group_snap(values, tol):
    """Within-tolerance groups → snap to max."""
    groups = []
    for v in sorted(set(values)):
        for g in groups:
            if abs(v - max(g)) <= tol: g.append(v); break
        else: groups.append([v])
    return {v: max(g) for g in groups for v in g}

def group_snap_min(values, tol):
    """Within-tolerance groups → snap to min."""
    groups = []
    for v in sorted(set(values)):
        for g in groups:
            if abs(v - max(g)) <= tol: g.append(v); break
        else: groups.append([v])
    return {v: min(g) for g in groups for v in g}

all_elements = [e for g in type_groups for e in g["elements"]]

# Capture raw values for delta report
raw = {id(e): (e["x"], e["y"], e["w"], e["h"]) for e in all_elements}

# Pass 1: H snap — within each row group, heights → max
for g in type_groups:
    snap = group_snap([e["h"] for e in g["elements"]], SNAP_TOL)
    for e in g["elements"]: e["h"] = snap[e["h"]]

# Pass 2: Y snap — within each row group, tops → min
for g in type_groups:
    snap = group_snap_min([e["y"] for e in g["elements"]], SNAP_TOL)
    for e in g["elements"]: e["y"] = snap[e["y"]]

# Pass 3: X snap — globally, lefts → min
x_snap = group_snap_min([e["x"] for e in all_elements], SNAP_TOL)
for e in all_elements: e["x"] = x_snap[e["x"]]

# Pass 4: W snap — per snapped-X column, widths → max
col_widths: dict = defaultdict(list)
for e in all_elements: col_widths[e["x"]].append(e["w"])
col_w_snap = {sx: group_snap(ws, SNAP_TOL) for sx, ws in col_widths.items()}
for e in all_elements: e["w"] = col_w_snap[e["x"]][e["w"]]

# Column grid
unique_xs = sorted(col_widths.keys())
columns = []
for i, sx in enumerate(unique_xs):
    canon_w = max(col_w_snap[sx].values())
    gap = (unique_xs[i+1] - (sx + canon_w)) if i+1 < len(unique_xs) else None
    members = [e["elem_id"] if e["kind"]=="blob" else "TEXT"
               for e in all_elements if e["x"] == sx]
    columns.append({"x": sx, "w": canon_w, "gap": gap, "members": members})

print(f"  {len(columns)} columns after snapping")


# ─────────────────────────────────────────────────────────────────────────────
# Snap report (text)
# ─────────────────────────────────────────────────────────────────────────────
report_lines = [
    f"SNAP REPORT  (vv_layout.py)",
    f"Template : {TEMPLATE}",
    f"Content  : {CONTENT}",
    f"SNAP_TOL : {SNAP_TOL}px",
    "",
    "── COLUMN GRID ──────────────────────────────────────────────",
    f"  {'COL':<6}  {'X':>6}  {'W':>6}  {'GAP→':>8}  ELEMENTS",
]
for i, col in enumerate(columns):
    gap_str = f"{col['gap']:>+5}px" if col["gap"] is not None else "   —  "
    report_lines.append(
        f"  COL{i+1:02d}  {col['x']:>6}  {col['w']:>6}  {gap_str}  "
        f"{', '.join(col['members'][:6])}"
        + ("…" if len(col["members"]) > 6 else "")
    )
report_lines += ["", "── PER-ELEMENT SNAP DELTAS ──────────────────────────────────", ""]
prev_row = None
for g in type_groups:
    if g["tg_id"] != prev_row:
        report_lines.append(f"  {g['tg_id']}")
        prev_row = g["tg_id"]
    for e in g["elements"]:
        rx0, ry0, rw0, rh0 = raw[id(e)]
        dx, dy = e["x"]-rx0, e["y"]-ry0
        dw, dh = e["w"]-rw0, e["h"]-rh0
        label = e.get("elem_id","TEXT") if e["kind"]=="blob" else "TEXT"
        raw_str = f"raw=({rx0},{ry0}) {rw0}×{rh0}"
        snp_str = f"snapped=({e['x']},{e['y']}) {e['w']}×{e['h']}"
        delta   = ("no change" if dx==dy==dw==dh==0
                   else f"Δx={dx:+d} Δy={dy:+d} Δw={dw:+d} Δh={dh:+d}")
        report_lines.append(f"    {label:<14} {raw_str:<28} {snp_str:<30} {delta}")

report_lines += ["", "─"*62, ""]
report_path = OUT / "snap_report.txt"
report_path.write_text("\n".join(report_lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Row-group colour palette
# ─────────────────────────────────────────────────────────────────────────────
def _palette(n):
    cols = []
    for i in range(n):
        h = i / max(n, 1)
        r_, g_, b_ = colorsys.hsv_to_rgb(h, 0.80, 0.95)
        cols.append((int(r_*255), int(g_*255), int(b_*255)))
    return cols

palette   = _palette(len(type_groups))
tg_colour = {g["tg_id"]: palette[i] for i, g in enumerate(type_groups)}


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3: HTML emission
# ─────────────────────────────────────────────────────────────────────────────

def _css_border_radius(region, r_px):
    c = region.get("corners", {})
    def v(k): return f"{r_px}px" if c.get(k, ("square",))[0] == "rounded" else "0"
    tl, tr, br, bl = v("tl"), v("tr"), v("br"), v("bl")
    if all(x == "0" for x in (tl, tr, br, bl)): return ""
    return f"{tl} {tr} {br} {bl}"

def _lum(rgb):
    return 0.299*rgb[0] + 0.587*rgb[1] + 0.114*rgb[2]

def _hex(rgb):
    return "#%02x%02x%02x" % tuple(rgb)

# Build per-region element lists (sorted by row group order, elements sorted by x)
region_element_map: dict[str, list] = {r["id"]: [] for r in regions}
for g in type_groups:
    for e in g["elements"]:
        region_element_map[g["region_id"]].append(e)

# Compute layout gap between containers from raw image positions
# (gap = space between bottom of one container and top of next)
layout_gaps = []
for i in range(len(regions)-1):
    bot = regions[i]["y"] + regions[i]["h"]
    top = regions[i+1]["y"]
    layout_gaps.append(max(0, top - bot))
layout_gap = max(set(layout_gaps), key=layout_gaps.count) if layout_gaps else 0
margin_left = regions[0]["x"] if regions else 0

# CSS custom properties
container_w = max(r["w_snapped"] for r in regions)
container_total_h = (sum(r["h_snapped"] for r in regions)
                     + layout_gap * (len(regions)-1))

# --- element CSS/HTML ---
elem_css_rules = []
elem_html_by_region: dict[str, list[str]] = {r["id"]: [] for r in regions}

for g in type_groups:
    tg_id  = g["tg_id"]
    col    = tg_colour[tg_id]
    col_hex = _hex(col)
    r_obj  = next(r for r in regions if r["id"] == g["region_id"])

    for e in g["elements"]:
        rid = g["region_id"]
        # Container-relative position
        left = e["x"] - r_obj["x"]
        top  = e["y"] - r_obj["y"]
        w, h = e["w"], e["h"]

        if e["kind"] == "blob":
            bg_rgb  = e["med_rgb"]
            bg_hex  = _hex(bg_rgb)
            bg_lum  = _lum(bg_rgb)
            label_c = "#000" if bg_lum > 128 else "#fff"
            label   = e.get("elem_id", "BLOB")
            html = (
                f'    <div class="elem blob" data-id="{label}" data-row="{tg_id}"\n'
                f'         style="left:{left}px;top:{top}px;width:{w}px;height:{h}px;'
                f'background:{bg_hex};opacity:0.75;outline:2px solid {col_hex};">\n'
                f'      <span class="elem-label" style="color:{col_hex};">{label}</span>\n'
                f'    </div>'
            )
        else:
            # Text zone: transparent bg, actual OCR text
            txt       = e.get("text", "")
            r_bg_lum  = _lum(r_obj["median_rgb"])
            text_col  = "#fff" if r_bg_lum < 128 else "#000"
            html = (
                f'    <div class="elem text-zone" data-row="{tg_id}"\n'
                f'         style="left:{left}px;top:{top}px;width:{w}px;height:{h}px;'
                f'outline:2px dashed {col_hex};">\n'
                f'      <span class="elem-text" style="color:{text_col};">{txt}</span>\n'
                f'    </div>'
            )
        elem_html_by_region[rid].append(html)

# --- region HTML blocks ---
region_blocks = []
for r in regions:
    rid    = r["id"].lower()
    br     = _css_border_radius(r, canonical_r)
    elems  = "\n".join(elem_html_by_region[r["id"]]) or "    <!-- no elements detected -->"

    styles = [
        f"background:{r['hex']}",
        f"width:{r['w_snapped']}px",
        f"height:{r['h_snapped']}px",
        "position:relative",
        "flex-shrink:0",
        "overflow:visible",
    ]
    if br: styles.append(f"border-radius:{br}")

    region_blocks.append(
        f'  <div class="region region-{rid}" data-id="{r["id"]}"\n'
        f'       style="{";".join(styles)}">\n'
        f'{elems}\n'
        f'  </div>'
    )

regions_html = "\n".join(region_blocks)

# --- row-group legend ---
legend_items = []
for i, g in enumerate(type_groups):
    col = tg_colour[g["tg_id"]]
    legend_items.append(
        f'<span class="legend-item">'
        f'<span class="legend-swatch" style="background:#%02x%02x%02x;"></span>'
        f'{g["tg_id"]}'
        f'</span>' % col
    )
legend_html = "\n  ".join(legend_items)

# --- full HTML ---
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>VectorVision HTML Probe — {TEMPLATE.stem}</title>
  <style>
    /* ── Reset ──────────────────────────────────────────────── */
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

    /* ── Page ───────────────────────────────────────────────── */
    html, body {{
      min-height: 100vh;
      background: #0a0a0a;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 40px 20px;
      font-family: monospace;
      color: #ccc;
    }}

    /* ── Header ─────────────────────────────────────────────── */
    .probe-header {{
      width: {container_w}px;
      margin-bottom: 24px;
    }}
    .probe-header h1 {{
      font-size: 13px;
      color: #888;
      font-weight: normal;
      margin-bottom: 12px;
    }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      font-size: 11px;
    }}
    .legend-item {{
      display: flex;
      align-items: center;
      gap: 5px;
    }}
    .legend-swatch {{
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 2px;
      flex-shrink: 0;
    }}

    /* ── Layout container ──────────────────────────────────── */
    .layout {{
      display: flex;
      flex-direction: column;
      gap: {layout_gap}px;
    }}

    /* ── Elements ───────────────────────────────────────────── */
    .elem {{
      position: absolute;
      display: flex;
      align-items: flex-start;
      padding: 2px 3px;
    }}
    .elem-label {{
      font-size: 9px;
      font-weight: bold;
      line-height: 1;
      white-space: nowrap;
      text-shadow: 0 0 3px #000, 0 0 3px #000;
      pointer-events: none;
    }}
    .elem-text {{
      font-size: 9px;
      line-height: 1;
      white-space: nowrap;
      text-shadow: 0 0 3px #000, 0 0 3px #000;
      pointer-events: none;
    }}
    .text-zone {{
      background: transparent;
    }}

    /* ── Info footer ─────────────────────────────────────────── */
    .probe-footer {{
      width: {container_w}px;
      margin-top: 24px;
      font-size: 11px;
      color: #555;
      line-height: 1.8;
    }}
  </style>
</head>
<body>

  <div class="probe-header">
    <h1>BLOB HTML PROBE  ·  Stage 3  ·  {TEMPLATE.name}  +  {CONTENT.name}
    ·  {total_blobs} blobs + {total_text} text zones
    ·  {len(type_groups)} row groups  ·  SNAP_TOL={SNAP_TOL}px  ·  R={canonical_r}px</h1>
    <div class="legend">
  {legend_html}
    </div>
  </div>

  <div class="layout">
{regions_html}
  </div>

  <div class="probe-footer">
    Template: {TEMPLATE} ({src_w}×{src_h}px)<br>
    Content:  {CONTENT}<br>
    Containers: {len(regions)}  ·  Layout gap: {layout_gap}px  ·  Margin-left: {margin_left}px<br>
    Columns: {len(columns)}  ·  canonical_r: {canonical_r}px
  </div>

</body>
</html>
"""

html_path = OUT / "reconstruction.html"
html_path.write_text(html, encoding="utf-8")

print(f"\n  → {html_path}")
print(f"  → {report_path}")
print(f"\nDone.  {len(regions)} containers  ·  {len(type_groups)} row groups  "
      f"·  {len(all_elements)} elements  ·  {len(columns)} columns")
