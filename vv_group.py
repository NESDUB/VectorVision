#!/usr/bin/env python3
"""
vv_group.py  —  Stage 1: Within-Container Row Grouping

Groups blobs (and text zones) that are inside the SAME container AND on the
same horizontal plane.  Two elements are on the same horizontal plane when
their Y ranges overlap (or come within ROW_Y_TOL pixels of each other).

This produces one Type Group per (container, horizontal row), e.g.:
  R1.ROW01 — the five MORNE letterforms in R1  (same row, similar heights)
  R1.ROW02 — the two horizontal rules in R1    (same row, same thin height)
  R1.ROW03 — the top icon/badge in R1          (separate row)
  R2.ROW01 — the five MORNE letterforms in R2  (separate group from R1)
  …

Text zones detected by Tesseract are included and assigned to whichever
row their Y range falls into.

Output:
  out_vv_group/TYPE_PROBE.png    — canvas: elements coloured by group
  out_vv_group/type_groups.txt   — full report

Usage:
  python vv_group.py <template.png> <content.png> [output_dir]
"""
from __future__ import annotations
import sys, re, colorsys
import numpy as np
import cv2
from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance

import importlib.util as _ilu
_s = _ilu.spec_from_file_location("shared", Path(__file__).with_name("vv_engine.py"))
shared = _ilu.module_from_spec(_s); _s.loader.exec_module(shared)

TEMPLATE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/Users/nes/Desktop/MORNE Template.png")
CONTENT  = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/Users/nes/Desktop/MORNE.png")
OUT      = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).parent / "out_vv_group"
OUT.mkdir(parents=True, exist_ok=True)

# ── Detection settings (must match vv_detect.py exactly) ─────────────────────
DIFF_THR      = 10
TEXT_DIFF_THR = 20
MIN_AREA      = 40
MORPH_CLOSE_W = 6
MASK_DILATE   = 0
TEXT_PAD      = 4

# ── Row-grouping settings ──────────────────────────────────────────────────────
ROW_Y_TOL = 10   # px — Y ranges within this distance are considered the same row
                 # (handles slight misalignment between blobs on the same visual row)

# ── Text detection settings ────────────────────────────────────────────────────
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

# ── Tile display ───────────────────────────────────────────────────────────────
ZOOM_TARGET_W = 680
ZOOM_TARGET_H = 300
ZOOM_PAD      = 10
MAX_ZOOM      = 14
MIN_ZOOM      = 1.5
BG_DARK       = (18, 18, 18)


# ─────────────────────────────────────────────────────────────────────────────
# Load images
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nBlob Type Probe  |  {TEMPLATE.name}  +  {CONTENT.name}")
print("=" * 62)

img_t, arr_t, regions = shared.detect_regions(TEMPLATE)
img_c = Image.open(CONTENT).convert("RGB")
arr_c = np.array(img_c)

global_diff = np.abs(arr_c.astype(int) - arr_t.astype(int)).max(axis=2).astype(np.uint8)
global_mask = (global_diff > DIFF_THR).astype(np.uint8) * 255

# Content bbox per container (for text crop alignment)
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
        crop_up = half_crop.resize((round((hx1-hx0)*TESS_UPSCALE), round(cbh*TESS_UPSCALE)), Image.LANCZOS)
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
        if any(abs(cx-sc[0]) < bw*0.5 and abs(cy-sc[1]) < bh for sc in seen): continue
        seen.append((cx, cy))
        detections.append({"x":x1,"y":y1,"w":bw,"h":bh,"text":txt,
                           "conf":round(sum(ln["confs"])/len(ln["confs"]),1),
                           "word_boxes":wbs, "kind":"text"})
    detections.sort(key=lambda d: (d["y"], d["x"]))
    return detections


# ─────────────────────────────────────────────────────────────────────────────
# Blob detection
# ─────────────────────────────────────────────────────────────────────────────
all_text_zones: dict[str, list] = {}
blob_mask = global_mask.copy()

for r in regions:
    tzones = detect_text_zones(r)
    all_text_zones[r["id"]] = tzones
    for tz in tzones:
        y0=max(0,tz["y"]-TEXT_PAD); y1=min(blob_mask.shape[0],tz["y"]+tz["h"]+TEXT_PAD)
        x0=max(0,tz["x"]-TEXT_PAD); x1=min(blob_mask.shape[1],tz["x"]+tz["w"]+TEXT_PAD)
        blob_mask[y0:y1, x0:x1] = 0

blobs_by_region: dict[str, list] = {}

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
            "cx": rx+float(cents[i][0]), "cy": ry+float(cents[i][1]),
            "med_rgb": med_rgb,
            "label_mask": (labels==i),
            "region_offset": (rx, ry),
            "kind": "blob",
        })
    blobs.sort(key=lambda b: (b["y"], b["x"]))
    blobs_by_region[r["id"]] = blobs

total_blobs = sum(len(v) for v in blobs_by_region.values())
total_text  = sum(len(v) for v in all_text_zones.values())
print(f"  {total_blobs} blobs + {total_text} text zones across {len(regions)} containers")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: Within-container horizontal row grouping
#
# For each container, collect all elements (blobs + text zones) and group
# them by Y-range overlap using union-find.  Two elements are in the same
# row when their vertical extents overlap or are within ROW_Y_TOL pixels.
# ─────────────────────────────────────────────────────────────────────────────

def _row_groups(elements, row_y_tol=ROW_Y_TOL):
    """
    Given a list of elements each with keys "y" and "h", returns a list of
    rows (each row is a list of elements), sorted top-to-bottom.
    Uses union-find on Y-range proximity.
    """
    n = len(elements)
    if n == 0:
        return []

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        pi, pj = find(i), find(j)
        if pi != pj:
            parent[pi] = pj

    for i in range(n):
        for j in range(i+1, n):
            ei, ej = elements[i], elements[j]
            # Y ranges overlap or are within row_y_tol
            top = max(ei["y"], ej["y"])
            bot = min(ei["y"] + ei["h"], ej["y"] + ej["h"])
            if bot >= top - row_y_tol:
                union(i, j)

    rows: dict = {}
    for i, e in enumerate(elements):
        root = find(i)
        rows.setdefault(root, []).append(e)

    # Sort rows top-to-bottom by their topmost element Y, elements within
    # each row left-to-right
    sorted_rows = sorted(rows.values(), key=lambda row: min(e["y"] for e in row))
    for row in sorted_rows:
        row.sort(key=lambda e: e["x"])
    return sorted_rows


# Build type groups: one group per (container, row)
type_groups: list[dict] = []

for r in regions:
    all_elements = blobs_by_region[r["id"]] + all_text_zones[r["id"]]
    rows = _row_groups(all_elements)

    for row_idx, row in enumerate(rows, 1):
        tg_id = f"{r['id']}.ROW{row_idx:02d}"
        ws = [e["w"] for e in row]; hs = [e["h"] for e in row]
        for e in row:
            e["tg_id"] = tg_id
        type_groups.append({
            "tg_id":       tg_id,
            "region_id":   r["id"],
            "row_idx":     row_idx,
            "elements":    row,
            "n_blobs":     sum(1 for e in row if e["kind"]=="blob"),
            "n_text":      sum(1 for e in row if e["kind"]=="text"),
            "w_range":     (min(ws), max(ws)),
            "h_range":     (min(hs), max(hs)),
            "y_range":     (min(e["y"] for e in row),
                            max(e["y"]+e["h"] for e in row)),
        })

total_groups = len(type_groups)
print(f"  {total_groups} row group(s) at ROW_Y_TOL={ROW_Y_TOL}px")


# ─────────────────────────────────────────────────────────────────────────────
# Colour palette — one colour per group
# ─────────────────────────────────────────────────────────────────────────────
def _palette(n):
    cols = []
    for i in range(n):
        r_, g_, b_ = colorsys.hsv_to_rgb(i / max(n, 1), 0.80, 0.95)
        cols.append((int(r_*255), int(g_*255), int(b_*255)))
    return cols

palette    = _palette(total_groups)
tg_colour  = {g["tg_id"]: palette[i] for i, g in enumerate(type_groups)}


# ─────────────────────────────────────────────────────────────────────────────
# Stdout + file report
# ─────────────────────────────────────────────────────────────────────────────
report = []
def rpt(*a):
    line = " ".join(str(x) for x in a)
    print(line); report.append(line)

rpt()
rpt("BLOB TYPE GROUPING REPORT  (within-container horizontal rows)")
rpt(f"Template  : {TEMPLATE}")
rpt(f"Content   : {CONTENT}")
rpt(f"ROW_Y_TOL : {ROW_Y_TOL}px")
rpt(f"Blobs: {total_blobs}   Text zones: {total_text}   Row groups: {total_groups}")

for g in type_groups:
    col = tg_colour[g["tg_id"]]
    rpt()
    rpt("─" * 62)
    rpt(f"  {g['tg_id']}  "
        f"blobs={g['n_blobs']}  text={g['n_text']}  "
        f"W=[{g['w_range'][0]}‥{g['w_range'][1]}]  "
        f"H=[{g['h_range'][0]}‥{g['h_range'][1]}]  "
        f"Y=[{g['y_range'][0]}‥{g['y_range'][1]}]  "
        f"colour=#{col[0]:02x}{col[1]:02x}{col[2]:02x}")
    for e in g["elements"]:
        if e["kind"] == "blob":
            rpt(f"    BLOB  {e['elem_id']:12s}  {e['w']}×{e['h']}px  area={e['area']}  @ ({e['x']},{e['y']})")
        else:
            rpt(f"    TEXT  {e['w']}×{e['h']}px  conf={e['conf']:.0f}%  @ ({e['x']},{e['y']})  \"{e['text']}\"")

rpt()
rpt("─" * 62)
report_path = OUT / "type_groups.txt"
report_path.write_text("\n".join(report), encoding="utf-8")
print(f"\n  → {report_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Tile builders
# ─────────────────────────────────────────────────────────────────────────────
def _base_tile(x, y, w, h, col, badge_text):
    """Shared zoomed-crop tile with colour outline and badge."""
    cx0=max(0,x-ZOOM_PAD); cy0=max(0,y-ZOOM_PAD)
    cx1=min(img_c.width,x+w+ZOOM_PAD); cy1=min(img_c.height,y+h+ZOOM_PAD)
    patch = img_c.crop((cx0,cy0,cx1,cy1))
    pw, ph = patch.size
    avail_h = ZOOM_TARGET_H - 90
    zf = max(MIN_ZOOM, min(MAX_ZOOM, min(ZOOM_TARGET_W/max(pw,1), avail_h/max(ph,1))))
    zw, zh = round(pw*zf), round(ph*zf)
    zoomed = patch.resize((zw,zh), Image.LANCZOS)
    draw = ImageDraw.Draw(zoomed)
    def s2z(sx,sy): return (round((sx-cx0)*zf), round((sy-cy0)*zf))
    zx0,zy0 = s2z(x,y); zx1,zy1 = s2z(x+w,y+h)
    for t in range(1,4): draw.rectangle([zx0-t,zy0-t,zx1+t,zy1+t], outline=col, width=1)
    bw_px = max(80, len(badge_text)*7+12)
    draw.rectangle([zx0, zy0-22, zx0+bw_px, zy0], fill=col)
    draw.text((zx0+5, zy0-19), badge_text, fill=(0,0,0))
    tile = Image.new("RGB", (ZOOM_TARGET_W, ZOOM_TARGET_H), BG_DARK)
    px = (ZOOM_TARGET_W-zw)//2
    tile.paste(zoomed, (px, 0))
    td = ImageDraw.Draw(tile)
    td.rectangle([px-2,0,px+zw+2,zh+2], outline=col, width=2)
    return tile, td, zh

def make_blob_tile(elem, g):
    col   = tg_colour[elem["tg_id"]]
    badge = f"{elem['tg_id']} · {elem['elem_id']}"
    tile, td, zh = _base_tile(elem["x"],elem["y"],elem["w"],elem["h"],col,badge)
    ly = zh + 10
    td.text((6,   ly), elem["tg_id"],             fill=col)
    td.text((100, ly), elem["elem_id"],            fill=(160,160,160))
    td.text((240, ly), f"{elem['w']}×{elem['h']}px", fill=(180,180,180))
    td.text((380, ly), f"area={elem['area']}",     fill=(180,180,180))
    ly += 22
    hex_c = "#%02x%02x%02x" % elem["med_rgb"]
    td.text((6,   ly), f"@ ({elem['x']},{elem['y']})", fill=(100,100,100))
    td.text((240, ly), f"med {hex_c}",             fill=(140,140,140))
    td.rectangle([390,ly,408,ly+14], fill=elem["med_rgb"], outline=(180,180,180), width=1)
    return tile

def make_text_tile(elem, g):
    col   = tg_colour[elem["tg_id"]]
    badge = f"{elem['tg_id']} · TEXT"
    tile, td, zh = _base_tile(elem["x"],elem["y"],elem["w"],elem["h"],col,badge)
    # Word boxes
    zoomed_draw = ImageDraw.Draw(tile)   # re-draw on tile (already pasted)
    ly = zh + 10
    td.text((6,   ly), elem["tg_id"],              fill=col)
    td.text((100, ly), "TEXT",                     fill=(60,220,100))
    td.text((180, ly), f"{elem['w']}×{elem['h']}px", fill=(180,180,180))
    td.text((320, ly), f"conf {elem['conf']:.0f}%", fill=(180,180,180))
    ly += 22
    label = f'"{elem["text"]}"'
    if len(label) > 68: label = label[:65]+'…"'
    td.text((6, ly), label, fill=(220,220,220))
    return tile


# ─────────────────────────────────────────────────────────────────────────────
# Canvas — dynamic height, organised by container then by row
# ─────────────────────────────────────────────────────────────────────────────
CW     = 3840
MARGIN = 48
GUTTER = 20
COLS   = 4
BODY_Y = 155
BODY_W = CW - MARGIN*2
TILE_W = (BODY_W - GUTTER*(COLS-1)) // COLS
TILE_H = round(TILE_W * ZOOM_TARGET_H / ZOOM_TARGET_W)

def _sim_height():
    cy = BODY_Y; ci = 0
    prev_region = None
    for g in type_groups:
        # Container divider
        if g["region_id"] != prev_region:
            if ci != 0: cy += TILE_H + GUTTER; ci = 0
            cy += 52   # container header
            prev_region = g["region_id"]
        # Row group header
        if ci != 0: cy += TILE_H + GUTTER; ci = 0
        cy += 44   # row header
        for _ in g["elements"]:
            ci += 1
            if ci >= COLS: ci=0; cy += TILE_H + GUTTER
        if ci != 0: cy += TILE_H + GUTTER; ci=0
        cy += 8
    return cy

content_bottom = _sim_height()
src_w, src_h   = img_c.size
ov_scale = (CW - MARGIN*2) / src_w
ov_h     = round(src_h * ov_scale)
CH       = content_bottom + 20 + ov_h + MARGIN + 60

im, _ = shared.canvas(
    w = CW, h = CH,
    title    = "BLOB TYPE PROBE  —  Stage 1: Within-Container Row Grouping",
    subtitle = (f"ROW_Y_TOL={ROW_Y_TOL}px  ·  {total_blobs} blobs + {total_text} text zones  ·  "
                f"{total_groups} row group(s)  ·  each colour = one row group"),
)
draw_main = ImageDraw.Draw(im)
cursor_x = MARGIN; cursor_y = BODY_Y; col_idx = 0
prev_region = None

for g in type_groups:
    col = tg_colour[g["tg_id"]]

    # ── Container header (once per container) ──────────────────────────────
    if g["region_id"] != prev_region:
        if col_idx != 0:
            cursor_y += TILE_H + GUTTER; col_idx=0; cursor_x=MARGIN
        r_obj = next(r for r in regions if r["id"] == g["region_id"])
        c_label = (f"{r_obj['id']}  ·  {r_obj['w']}×{r_obj['h']}px  ·  "
                   f"bg=#{r_obj['median_rgb'][0]:02x}{r_obj['median_rgb'][1]:02x}{r_obj['median_rgb'][2]:02x}")
        draw_main.rectangle([MARGIN, cursor_y, CW-MARGIN, cursor_y+40], fill=(20,20,20))
        draw_main.rectangle([MARGIN, cursor_y, CW-MARGIN, cursor_y+40], outline=shared.CYAN, width=2)
        draw_main.text((MARGIN+16, cursor_y+8), c_label, fill=shared.CYAN, font=shared.FONTS["small"])
        cursor_y += 52
        prev_region = g["region_id"]

    # ── Row group header ───────────────────────────────────────────────────
    if col_idx != 0:
        cursor_y += TILE_H + GUTTER; col_idx=0; cursor_x=MARGIN

    n_desc = f"{g['n_blobs']} blob(s)"
    if g["n_text"]: n_desc += f" + {g['n_text']} text zone(s)"
    row_label = (f"{g['tg_id']}  ·  {n_desc}  ·  "
                 f"W=[{g['w_range'][0]}‥{g['w_range'][1]}]  "
                 f"H=[{g['h_range'][0]}‥{g['h_range'][1]}]  "
                 f"Y=[{g['y_range'][0]}‥{g['y_range'][1]}]")
    draw_main.rectangle([MARGIN+8, cursor_y, CW-MARGIN-8, cursor_y+34], fill=(28,28,28))
    draw_main.rectangle([MARGIN+8, cursor_y, CW-MARGIN-8, cursor_y+34], outline=col, width=2)
    draw_main.text((MARGIN+20, cursor_y+7), row_label, fill=col, font=shared.FONTS["small"])
    cursor_y += 44

    # ── Element tiles ──────────────────────────────────────────────────────
    for e in g["elements"]:
        if e["kind"] == "blob":
            tile = make_blob_tile(e, g)
        else:
            tile = make_text_tile(e, g)
        scaled = tile.resize((TILE_W, TILE_H), Image.LANCZOS)
        im.paste(scaled, (cursor_x, cursor_y))
        col_idx += 1
        if col_idx >= COLS:
            col_idx=0; cursor_x=MARGIN; cursor_y += TILE_H + GUTTER
        else:
            cursor_x += TILE_W + GUTTER

    if col_idx != 0:
        cursor_y += TILE_H + GUTTER; col_idx=0; cursor_x=MARGIN
    cursor_y += 8


# ── Full-image overlay ─────────────────────────────────────────────────────────
ov_tw = round(src_w * ov_scale)
thumb = img_c.resize((ov_tw, ov_h), Image.LANCZOS)
over  = Image.new("RGBA", (ov_tw, ov_h), (0,0,0,0))
od    = ImageDraw.Draw(over)

for g in type_groups:
    col = tg_colour[g["tg_id"]]
    for e in g["elements"]:
        bx0=round(e["x"]*ov_scale); by0=round(e["y"]*ov_scale)
        bx1=round((e["x"]+e["w"])*ov_scale); by1=round((e["y"]+e["h"])*ov_scale)
        od.rectangle([bx0,by0,bx1,by1], outline=col+(220,), width=3)
        od.text((bx0+3, by0+2), g["tg_id"], fill=col+(255,))

thumb_rgba = Image.alpha_composite(thumb.convert("RGBA"), over).convert("RGB")
tx = MARGIN + ((CW-MARGIN*2) - ov_tw) // 2
ty = cursor_y + 20
im.paste(thumb_rgba, (tx, ty))
draw_main = ImageDraw.Draw(im)
draw_main.rectangle([tx,ty,tx+ov_tw,ty+ov_h], outline=shared.CYAN, width=2)
draw_main.text((tx+8, ty+6),
               "FULL IMAGE OVERLAY  —  elements coloured by row group",
               fill=shared.CYAN, font=shared.FONTS["small"])


# ── Save ───────────────────────────────────────────────────────────────────────
out_path = OUT / "TYPE_PROBE.png"
shared.save(im, out_path)
print(f"\nCanvas  : {out_path}")
print(f"Report  : {report_path}")
print(f"\nDone.  {total_blobs} blobs + {total_text} text zones  →  {total_groups} row group(s)  "
      f"at ROW_Y_TOL={ROW_Y_TOL}px")
