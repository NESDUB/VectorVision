#!/usr/bin/env python3
"""
vv_detect.py — VectorVision — Connected-Component Blob Detection

For each container: diffs content vs template, runs connectedComponentsWithStats
on the mask, and shows every blob as a zoomed tile so you can visually sign off
on each detection.

Output:
  out_vv_detect/BLOB_PROBE.png        — 4K canvas, all blobs per container
  out_vv_detect/blob_detections.txt   — full report

Usage:
  python vv_detect.py <template.png> <content.png> [output_dir]
"""
from __future__ import annotations
import sys, re
import numpy as np
import cv2
from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

import importlib.util as _ilu
_s = _ilu.spec_from_file_location("shared", Path(__file__).with_name("vv_engine.py"))
shared = _ilu.module_from_spec(_s); _s.loader.exec_module(shared)

TEMPLATE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/Users/nes/Desktop/MORNE Template.png")
CONTENT  = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/Users/nes/Desktop/MORNE.png")
OUT      = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).parent / "out_vv_detect"
OUT.mkdir(parents=True, exist_ok=True)

# ── Settings ───────────────────────────────────────────────────────────────────
DIFF_THR      = 10    # blob detection threshold — lower = tighter bboxes on anti-aliased edges
TEXT_DIFF_THR = 20    # content-zone crop threshold for Tesseract — keep at 20 so the
                      # split-point and adaptive preprocessing stay at the tuned values
MIN_AREA     = 40     # discard blobs smaller than this (noise / anti-alias fringe)

# Tile display
ZOOM_TARGET_W = 680
ZOOM_TARGET_H = 300
ZOOM_PAD      = 10
MAX_ZOOM      = 14
MIN_ZOOM      = 1.5

# Size-based colour coding
AREA_LARGE   = 5000   # blobs above this = major graphic element (pink)
AREA_MEDIUM  = 300    # blobs above this = label / rule (gold)
                      # blobs below     = fragment / noise (gray)

# Morphological close before connected components — merges thin slivers like
# barcode bars (~2-5px gaps) without collapsing wider elements (MORNE letters
# have 16px+ inter-letter gaps so they stay separate).
MORPH_CLOSE_W = 6     # horizontal close kernel width (px); fills gaps ≤ K-1 px
                      # at DIFF_THR=10 barcode gaps ≈ 1px → closed; letter gaps ≈ 8px → kept
MASK_DILATE   = 0     # disabled — bbox tightness is controlled via DIFF_THR instead

COL_LARGE    = (255, 100, 200)   # pink  — hero graphic elements
COL_MEDIUM   = (255, 215,  50)   # gold  — labels, rules, icons
COL_SMALL    = (140, 140, 140)   # gray  — fragments / noise
COL_TEXT     = (60,  220, 100)   # green — text zones (from Tesseract)

BG_DARK      = (18, 18, 18)
MASK_FG      = (165, 69, 49)     # oxide — mask visualisation foreground
MASK_BG      = (240, 239, 236)   # paper — mask visualisation background

# ── Text detection settings (mirrors text_probe.py exactly) ───────────────────
try:
    import pytesseract
    _OCR = True
except ImportError:
    _OCR = False
    print("WARNING: pytesseract not found — text masking disabled")

TESS_PSM       = 11
TESS_UPSCALE   = 3.0
MIN_WORD_CONF  = 50
MIN_LINE_H     = 11
MAX_LINE_H     = 28
MIN_ALPHA_LEN  = 3
BG_LUM_INVERT  = 140
CONTRAST_BOOST = 1.8


# ── Load images ────────────────────────────────────────────────────────────────
print(f"\nBlob Probe  |  {TEMPLATE.name}  +  {CONTENT.name}")
print("=" * 62)

img_t, arr_t, regions = shared.detect_regions(TEMPLATE)
img_c  = Image.open(CONTENT).convert("RGB")
arr_c  = np.array(img_c)

global_diff = np.abs(arr_c.astype(int) - arr_t.astype(int)).max(axis=2).astype(np.uint8)
global_mask = (global_diff > DIFF_THR).astype(np.uint8) * 255

# Attach content bounding box (padding-trimmed) to each container — same logic
# as text_probe.py so Tesseract sees the real content zone, not the empty border.
# Uses TEXT_DIFF_THR (not DIFF_THR) so the crop split-point stays at the
# tuned value regardless of the blob detection threshold.
_text_mask = (np.abs(arr_c.astype(int) - arr_t.astype(int)).max(axis=2) > TEXT_DIFF_THR).astype(float)
_mask_f = _text_mask
for r in regions:
    x, y, w, h = r["x"], r["y"], r["w"], r["h"]
    lm = _mask_f[y:y+h, x:x+w]
    cr = np.where(lm.mean(axis=1) >= 0.02)[0]
    cc = np.where(lm.mean(axis=0) >= 0.02)[0]
    if len(cr) and len(cc):
        r["cbx"] = x + int(cc[0])
        r["cby"] = y + int(cr[0])
        r["cbw"] = int(cc[-1] - cc[0] + 1)
        r["cbh"] = int(cr[-1] - cr[0] + 1)
    else:
        r["cbx"], r["cby"], r["cbw"], r["cbh"] = x, y, w, h


# ── Text detection (exact logic from text_probe.py) ───────────────────────────

def _preprocess_for_ocr(crop_pil, bg_lum):
    crop_l = crop_pil.convert("L")
    if bg_lum < BG_LUM_INVERT:
        arr_l = np.array(crop_l)
        arr_bin = cv2.adaptiveThreshold(arr_l, 255,
                      cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                      cv2.THRESH_BINARY_INV, 61, 15)
        return Image.fromarray(arr_bin)
    return ImageEnhance.Contrast(crop_l).enhance(CONTRAST_BOOST)


def detect_text_zones(container):
    """
    Returns list of text detection dicts with absolute bbox coords.
    Identical logic to text_probe.py — perfected Tesseract configuration.
    """
    if not _OCR:
        return []

    cbx, cby, cbw, cbh = container["cbx"], container["cby"], container["cbw"], container["cbh"]
    r_med, g_med, b_med = container["median_rgb"]
    bg_lum = 0.299 * r_med + 0.587 * g_med + 0.114 * b_med

    all_words = []
    mid = cbw // 2
    tiles = ([(0, cbw)] if bg_lum >= BG_LUM_INVERT
             else [(0, cbw), (mid - 20, cbw - (mid - 20))])

    for tile_idx, (hx0, hw) in enumerate(tiles):
        hx0 = max(0, hx0); hx1 = min(cbw, hx0 + hw)
        half_crop = img_c.crop((cbx + hx0, cby, cbx + hx1, cby + cbh))
        sw = round((hx1 - hx0) * TESS_UPSCALE)
        sh = round(cbh * TESS_UPSCALE)
        crop_up = half_crop.resize((sw, sh), Image.LANCZOS)
        preprocessed = _preprocess_for_ocr(crop_up, bg_lum)

        raw = pytesseract.image_to_data(
            preprocessed, config=f"--psm {TESS_PSM} --oem 3",
            output_type=pytesseract.Output.DICT
        )
        for i, txt in enumerate(raw["text"]):
            txt = str(txt).strip()
            conf = int(raw["conf"][i])
            if not txt or conf < MIN_WORD_CONF:
                continue
            wl = round(raw["left"][i]   / TESS_UPSCALE) + cbx + hx0
            wt = round(raw["top"][i]    / TESS_UPSCALE) + cby
            ww = round(raw["width"][i]  / TESS_UPSCALE)
            wh = round(raw["height"][i] / TESS_UPSCALE)
            all_words.append({
                "text": txt, "conf": conf,
                "x": wl, "y": wt, "w": ww, "h": wh,
                "key": (tile_idx, raw["block_num"][i], raw["par_num"][i], raw["line_num"][i]),
            })

    # Group into lines
    lines: dict = {}
    for w in all_words:
        k = w["key"]
        if k not in lines:
            lines[k] = {"words": [], "boxes": [], "confs": []}
        lines[k]["words"].append(w["text"])
        lines[k]["boxes"].append((w["x"], w["y"], w["w"], w["h"]))
        lines[k]["confs"].append(w["conf"])

    detections = []
    seen_centres = []
    for ln in lines.values():
        wbs = ln["boxes"]
        x1 = min(b[0] for b in wbs);          y1 = min(b[1] for b in wbs)
        x2 = max(b[0] + b[2] for b in wbs);   y2 = max(b[1] + b[3] for b in wbs)
        bw, bh = x2 - x1, y2 - y1
        if bh < MIN_LINE_H or bh > MAX_LINE_H:
            continue
        txt = " ".join(ln["words"])
        if len(re.sub(r'[^A-Za-z0-9]', '', txt)) < MIN_ALPHA_LEN:
            continue
        # Dedup
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if any(abs(cx - sc[0]) < bw * 0.5 and abs(cy - sc[1]) < bh for sc in seen_centres):
            continue
        seen_centres.append((cx, cy))
        avg_conf = round(sum(ln["confs"]) / len(ln["confs"]), 1)
        detections.append({
            "x": x1, "y": y1, "w": bw, "h": bh,
            "text": txt, "conf": avg_conf,
            "word_boxes": wbs,
        })

    detections.sort(key=lambda d: (d["y"], d["x"]))
    return detections


# ── Detect text zones for all containers, then erase them from the blob mask ──

all_text_zones = {}
blob_mask = global_mask.copy()   # this is what blobs will be detected on

for r in regions:
    tzones = detect_text_zones(r)
    all_text_zones[r["id"]] = tzones
    # Erase each text bbox from the blob mask with a small pad so letter edges don't leak
    TEXT_PAD = 4
    for tz in tzones:
        y0 = max(0, tz["y"] - TEXT_PAD)
        y1 = min(blob_mask.shape[0], tz["y"] + tz["h"] + TEXT_PAD)
        x0 = max(0, tz["x"] - TEXT_PAD)
        x1 = min(blob_mask.shape[1], tz["x"] + tz["w"] + TEXT_PAD)
        blob_mask[y0:y1, x0:x1] = 0

# Dilate blob_mask to recover anti-aliased edge pixels excluded by DIFF_THR
if MASK_DILATE > 0:
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MASK_DILATE*2+1, MASK_DILATE*2+1))
    blob_mask = cv2.dilate(blob_mask, dk)


def blob_colour(area):
    if area >= AREA_LARGE:  return COL_LARGE
    if area >= AREA_MEDIUM: return COL_MEDIUM
    return COL_SMALL


# ── Detect blobs per container ─────────────────────────────────────────────────
all_blobs = {}   # { region_id: [ blob_dict, ... ] }

for r in regions:
    rx, ry, rw, rh = r["x"], r["y"], r["w"], r["h"]
    region_mask = blob_mask[ry:ry+rh, rx:rx+rw]

    if MORPH_CLOSE_W > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (MORPH_CLOSE_W, 1)
        )
        region_mask = cv2.morphologyEx(region_mask, cv2.MORPH_CLOSE, kernel)

    num, labels, stats, cents = cv2.connectedComponentsWithStats(
        region_mask, connectivity=8
    )

    blobs = []
    for i in range(1, num):   # skip background (label 0)
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_AREA:
            continue
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx = float(cents[i][0])
        cy = float(cents[i][1])

        # Sample median colour of blob pixels in content image
        blob_px_mask = (labels == i)
        content_crop = arr_c[ry:ry+rh, rx:rx+rw]
        blob_pixels  = content_crop[blob_px_mask]
        med_rgb      = tuple(int(v) for v in np.median(blob_pixels, axis=0))

        blobs.append({
            "id":      f"{r['id']}.B{len(blobs)+1:02d}",
            "x":       rx + bx,   # absolute image coords
            "y":       ry + by,
            "w":       bw,
            "h":       bh,
            "area":    area,
            "cx":      rx + cx,
            "cy":      ry + cy,
            "med_rgb": med_rgb,
            "colour":  blob_colour(area),
            "label_mask": labels == i,   # local mask (within region crop)
            "region_offset": (rx, ry),
        })

    # Sort top-to-bottom, left-to-right
    blobs.sort(key=lambda b: (b["y"], b["x"]))
    all_blobs[r["id"]] = blobs


# ── Stdout report ──────────────────────────────────────────────────────────────
report = []
def rpt(*args):
    line = " ".join(str(a) for a in args)
    print(line); report.append(line)

rpt()
rpt("BLOB PROBE ASSESSMENT")
rpt(f"Template : {TEMPLATE}")
rpt(f"Content  : {CONTENT}")
rpt(f"diff_thr={DIFF_THR}  min_area={MIN_AREA}")

total_blobs = sum(len(all_blobs[r["id"]]) for r in regions)
total_text  = sum(len(all_text_zones[r["id"]]) for r in regions)

for r in regions:
    blobs  = all_blobs[r["id"]]
    tzones = all_text_zones[r["id"]]
    rpt()
    rpt("═" * 62)
    rpt(f"  {r['id']}  {r['w']}×{r['h']}px  bg=#{r['median_rgb'][0]:02x}{r['median_rgb'][1]:02x}{r['median_rgb'][2]:02x}")
    rpt(f"  TEXT ZONES : {len(tzones)}")
    for i, tz in enumerate(tzones, 1):
        rpt(f"  [T{i:02d}]  TEXT  {tz['w']}×{tz['h']}px  @ ({tz['x']},{tz['y']})  "
            f"conf={tz['conf']:.0f}%  \"{tz['text']}\"")
    rpt(f"  GRAPHIC BLOBS : {len(blobs)}")
    rpt("─" * 62)
    for b in blobs:
        tag = "GRAPHIC" if b["area"] >= AREA_LARGE else ("LABEL" if b["area"] >= AREA_MEDIUM else "FRAG")
        rpt(f"  [{b['id']}]  {tag}  {b['w']}×{b['h']}px  area={b['area']}  @ ({b['x']},{b['y']})  "
            f"med=#{b['med_rgb'][0]:02x}{b['med_rgb'][1]:02x}{b['med_rgb'][2]:02x}")

rpt()
rpt("═" * 62)
rpt(f"Total blobs: {total_blobs}")

report_path = OUT / "blob_detections.txt"
report_path.write_text("\n".join(report))
print(f"\n  → {report_path}")


# ── Text zone tile builder ─────────────────────────────────────────────────────
def make_text_tile(tz, idx, container_id):
    x, y, w, h = tz["x"], tz["y"], tz["w"], tz["h"]
    col = COL_TEXT

    cx0 = max(0, x - ZOOM_PAD)
    cy0 = max(0, y - ZOOM_PAD)
    cx1 = min(img_c.width,  x + w + ZOOM_PAD)
    cy1 = min(img_c.height, y + h + ZOOM_PAD)
    patch = img_c.crop((cx0, cy0, cx1, cy1))
    pw, ph = patch.size

    avail_h = ZOOM_TARGET_H - 90
    zf = min(ZOOM_TARGET_W / max(pw, 1), avail_h / max(ph, 1))
    zf = max(MIN_ZOOM, min(MAX_ZOOM, zf))
    zw, zh = round(pw * zf), round(ph * zf)

    zoomed = patch.resize((zw, zh), Image.LANCZOS)
    draw   = ImageDraw.Draw(zoomed)

    def s2z(sx, sy):
        return (round((sx - cx0) * zf), round((sy - cy0) * zf))

    zx0, zy0 = s2z(x, y)
    zx1, zy1 = s2z(x + w, y + h)
    for t in range(1, 4):
        draw.rectangle([zx0-t, zy0-t, zx1+t, zy1+t], outline=col, width=1)

    # Word boxes in lighter green
    for wb in tz.get("word_boxes", []):
        wx0, wy0 = s2z(wb[0], wb[1])
        wx1, wy1 = s2z(wb[0]+wb[2], wb[1]+wb[3])
        draw.rectangle([wx0, wy0, wx1, wy1], outline=(0, 180, 80), width=1)

    badge = f"{container_id}.T{idx:02d}"
    bw_px = max(60, len(badge) * 8 + 12)
    draw.rectangle([zx0, zy0-22, zx0+bw_px, zy0], fill=col)
    draw.text((zx0+6, zy0-19), badge, fill=(0, 0, 0))

    tile = Image.new("RGB", (ZOOM_TARGET_W, ZOOM_TARGET_H), BG_DARK)
    tile.paste(zoomed, ((ZOOM_TARGET_W - zw) // 2, 0))
    td = ImageDraw.Draw(tile)
    px_ = (ZOOM_TARGET_W - zw) // 2
    td.rectangle([px_-2, 0, px_+zw+2, zh+2], outline=col, width=2)

    ly = zh + 10
    td.text((6,  ly), f"{container_id}.T{idx:02d}  TEXT",  fill=col)
    td.text((260, ly), f"{w}×{h}px",                       fill=(180,180,180))
    td.text((400, ly), f"conf {tz['conf']:.0f}%",          fill=(180,180,180))
    ly += 22
    txt_display = f'"{tz["text"]}"'
    if len(txt_display) > 72: txt_display = txt_display[:69] + '…"'
    td.text((6, ly), txt_display, fill=(220, 220, 220))

    return tile


# ── Graphic blob tile builder ──────────────────────────────────────────────────
def make_tile(blob):
    x, y, w, h = blob["x"], blob["y"], blob["w"], blob["h"]
    col = blob["colour"]

    # Padded crop from content image
    cx0 = max(0, x - ZOOM_PAD)
    cy0 = max(0, y - ZOOM_PAD)
    cx1 = min(img_c.width,  x + w + ZOOM_PAD)
    cy1 = min(img_c.height, y + h + ZOOM_PAD)
    patch = img_c.crop((cx0, cy0, cx1, cy1))
    pw, ph = patch.size

    # Zoom to fit tile
    avail_h = ZOOM_TARGET_H - 90
    zf = min(ZOOM_TARGET_W / max(pw, 1), avail_h / max(ph, 1))
    zf = max(MIN_ZOOM, min(MAX_ZOOM, zf))
    zw, zh = round(pw * zf), round(ph * zf)

    zoomed = patch.resize((zw, zh), Image.LANCZOS)
    draw   = ImageDraw.Draw(zoomed)

    def s2z(sx, sy):
        return (round((sx - cx0) * zf), round((sy - cy0) * zf))

    # Bounding box outline (3px thick)
    zx0, zy0 = s2z(x, y)
    zx1, zy1 = s2z(x + w, y + h)
    for t in range(1, 4):
        draw.rectangle([zx0-t, zy0-t, zx1+t, zy1+t], outline=col, width=1)

    # Centroid crosshair
    zcx, zcy = s2z(int(blob["cx"]), int(blob["cy"]))
    draw.line([(zcx-8, zcy), (zcx+8, zcy)], fill=col, width=2)
    draw.line([(zcx, zcy-8), (zcx, zcy+8)], fill=col, width=2)

    # ID badge
    badge = blob["id"]
    bw_px = max(60, len(badge) * 8 + 12)
    draw.rectangle([zx0, zy0-22, zx0+bw_px, zy0], fill=col)
    draw.text((zx0+6, zy0-19), badge, fill=(0, 0, 0))

    # ── Right half: mask visualisation ────────────────────────────────────────
    # Show the blob's exact pixel footprint in oxide on paper background
    rx0, ry0 = blob["region_offset"]
    # Extract local mask region for this blob
    lm = blob["label_mask"]   # bool array, shape = (region_h, region_w)
    lh, lw = lm.shape
    # Crop to blob bbox with padding (in region coords)
    bx_loc = x - rx0; by_loc = y - ry0
    p0x = max(0, bx_loc - ZOOM_PAD); p0y = max(0, by_loc - ZOOM_PAD)
    p1x = min(lw,  bx_loc + w + ZOOM_PAD)
    p1y = min(lh, by_loc + h + ZOOM_PAD)
    mask_crop = lm[p0y:p1y, p0x:p1x]
    # Render oxide/paper
    render = np.where(mask_crop[:,:,None], MASK_FG, MASK_BG).astype(np.uint8)
    mask_img = Image.fromarray(render, "RGB")
    mask_img = mask_img.resize((zw, zh), Image.NEAREST)
    md = ImageDraw.Draw(mask_img)
    # Outline on mask too
    for t in range(1, 3):
        md.rectangle([zx0-t, zy0-t, zx1+t, zy1+t], outline=col, width=1)

    # ── Assemble tile: source left | mask right ────────────────────────────────
    tile_inner_w = min(ZOOM_TARGET_W - 4, zw * 2 + 8)
    tile = Image.new("RGB", (ZOOM_TARGET_W, ZOOM_TARGET_H), BG_DARK)
    td = ImageDraw.Draw(tile)

    half = (ZOOM_TARGET_W - 8) // 2
    # Scale both panels to fit side by side
    sf = min(half / max(zw, 1), avail_h / max(zh, 1))
    sw_, sh_ = round(zw * sf), round(zh * sf)

    src_panel  = zoomed.resize((sw_, sh_), Image.LANCZOS)
    mask_panel = mask_img.resize((sw_, sh_), Image.LANCZOS)

    src_px  = 4 + (half - sw_) // 2
    mask_px = 4 + half + 4 + (half - sw_) // 2
    panel_y = (avail_h - sh_) // 2

    tile.paste(src_panel,  (src_px,  panel_y))
    tile.paste(mask_panel, (mask_px, panel_y))

    # Divider
    td.line([(ZOOM_TARGET_W//2, 0), (ZOOM_TARGET_W//2, avail_h)], fill=(60,60,60), width=1)

    # Label strip
    tag = "GRAPHIC" if blob["area"] >= AREA_LARGE else ("LABEL" if blob["area"] >= AREA_MEDIUM else "FRAG")
    ly  = avail_h + 8
    td.text((6,  ly),    blob["id"],                    fill=col)
    td.text((160, ly),   tag,                           fill=col)
    td.text((300, ly),   f"{w}×{h}px",                 fill=(180,180,180))
    td.text((430, ly),   f"area={blob['area']}",        fill=(180,180,180))
    ly += 22
    hex_col = "#%02x%02x%02x" % blob["med_rgb"]
    td.text((6,  ly),    f"@ ({x},{y})",                fill=(130,130,130))
    td.text((200, ly),   f"med {hex_col}",              fill=(180,180,180))
    # Colour chip
    td.rectangle([350, ly, 372, ly+14], fill=blob["med_rgb"], outline=(200,200,200), width=1)

    return tile


# ── Canvas layout constants ────────────────────────────────────────────────────
CW     = 3840
MARGIN = 48
GUTTER = 20
COLS   = 4

BODY_Y = 155
BODY_W = CW - MARGIN * 2
TILE_W = (BODY_W - GUTTER * (COLS - 1)) // COLS
TILE_H = round(TILE_W * ZOOM_TARGET_H / ZOOM_TARGET_W)

# ── Pre-simulate layout to find required canvas height ────────────────────────
def _sim_height():
    cy = BODY_Y
    ci = 0
    for r in regions:
        blobs  = all_blobs[r["id"]]
        tzones = all_text_zones[r["id"]]
        if ci != 0:
            cy += TILE_H + GUTTER
            ci = 0
        cy += 52   # container header
        if not blobs and not tzones:
            cy += 48
            continue
        for _ in range(len(tzones) + len(blobs)):
            ci += 1
            if ci >= COLS:
                ci = 0
                cy += TILE_H + GUTTER
        if ci != 0:
            cy += TILE_H + GUTTER
            ci = 0
        cy += 12
    return cy

content_bottom = _sim_height()

# Full-image overlay: always appended, sized to the content image aspect ratio
src_w, src_h = img_c.size
overlay_scale = (CW - MARGIN * 2) / src_w
overlay_th    = round(src_h * overlay_scale)
CH = content_bottom + 20 + overlay_th + MARGIN + 60   # 20 gap + label space

im, draw = shared.canvas(
    w        = CW,
    h        = CH,
    title    = "BLOB PROBE  —  Text + Connected-Component Element Isolation",
    subtitle = (
        f"diff_thr={DIFF_THR}  ·  min_area={MIN_AREA}  ·  "
        f"{total_text} text zone(s)  ·  {total_blobs} graphic blob(s)  across {len(regions)} containers  ·  "
        f"Green=text  Pink=graphic  Gold=label  Gray=fragment"
    ),
)
draw_main = ImageDraw.Draw(im)

cursor_x = MARGIN
cursor_y = BODY_Y
col_idx  = 0


def container_header(r, y):
    blobs  = all_blobs[r["id"]]
    tzones = all_text_zones[r["id"]]
    n_graphic = sum(1 for b in blobs if b["area"] >= AREA_LARGE)
    n_label   = sum(1 for b in blobs if AREA_MEDIUM <= b["area"] < AREA_LARGE)
    n_frag    = sum(1 for b in blobs if b["area"] < AREA_MEDIUM)
    label = (f"{r['id']}  ·  {r['w']}×{r['h']}px  ·  "
             f"bg=#{r['median_rgb'][0]:02x}{r['median_rgb'][1]:02x}{r['median_rgb'][2]:02x}  ·  "
             f"{len(tzones)} text  ·  {len(blobs)} blob(s)  —  "
             f"{n_graphic} graphic  {n_label} label  {n_frag} frag")
    draw_main.rectangle([MARGIN, y, CW-MARGIN, y+40], fill=(30,30,30))
    draw_main.rectangle([MARGIN, y, CW-MARGIN, y+40], outline=shared.CYAN, width=2)
    draw_main.text((MARGIN+16, y+8), label, fill=shared.CYAN, font=shared.FONTS["small"])
    return y + 52


for r in regions:
    blobs  = all_blobs[r["id"]]
    tzones = all_text_zones[r["id"]]

    if col_idx != 0:
        cursor_y += TILE_H + GUTTER
        col_idx = 0; cursor_x = MARGIN

    cursor_y = container_header(r, cursor_y)

    if not blobs and not tzones:
        draw_main.text((MARGIN+16, cursor_y+14), "(no elements detected)", fill=(120,120,120))
        cursor_y += 48
        continue

    # ── Text tiles first (green) ───────────────────────────────────────────────
    for ti, tz in enumerate(tzones, 1):
        tile   = make_text_tile(tz, ti, r["id"])
        scaled = tile.resize((TILE_W, TILE_H), Image.LANCZOS)
        im.paste(scaled, (cursor_x, cursor_y))
        col_idx += 1
        if col_idx >= COLS:
            col_idx = 0; cursor_x = MARGIN; cursor_y += TILE_H + GUTTER
        else:
            cursor_x += TILE_W + GUTTER

    # ── Graphic blob tiles (pink/gold/gray) ────────────────────────────────────
    for blob in blobs:
        tile   = make_tile(blob)
        scaled = tile.resize((TILE_W, TILE_H), Image.LANCZOS)
        im.paste(scaled, (cursor_x, cursor_y))

        col_idx += 1
        if col_idx >= COLS:
            col_idx = 0; cursor_x = MARGIN
            cursor_y += TILE_H + GUTTER
        else:
            cursor_x += TILE_W + GUTTER

    if col_idx != 0:
        cursor_y += TILE_H + GUTTER
        col_idx = 0; cursor_x = MARGIN
    cursor_y += 12


# ── Full-image overlay panel (always shown) ───────────────────────────────────
thumb_w = CW - MARGIN * 2
tw, th  = round(src_w * overlay_scale), overlay_th
thumb   = img_c.resize((tw, th), Image.LANCZOS)

over = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
od   = ImageDraw.Draw(over)

for r in regions:
    for b in all_blobs[r["id"]]:
        bx0 = round(b["x"] * overlay_scale)
        by0 = round(b["y"] * overlay_scale)
        bx1 = round((b["x"] + b["w"]) * overlay_scale)
        by1 = round((b["y"] + b["h"]) * overlay_scale)
        od.rectangle([bx0, by0, bx1, by1], outline=b["colour"] + (220,), width=2)

# Text zone boxes in green
for r in regions:
    for tz in all_text_zones[r["id"]]:
        bx0 = round(tz["x"] * overlay_scale)
        by0 = round(tz["y"] * overlay_scale)
        bx1 = round((tz["x"] + tz["w"]) * overlay_scale)
        by1 = round((tz["y"] + tz["h"]) * overlay_scale)
        od.rectangle([bx0, by0, bx1, by1], outline=COL_TEXT + (220,), width=2)

thumb_rgba = Image.alpha_composite(thumb.convert("RGBA"), over).convert("RGB")
tx = MARGIN + (thumb_w - tw) // 2
ty = cursor_y + 20
im.paste(thumb_rgba, (tx, ty))

draw_main = ImageDraw.Draw(im)
draw_main.rectangle([tx, ty, tx+tw, ty+th], outline=shared.CYAN, width=2)
draw_main.text((tx+8, ty+6), "FULL IMAGE OVERLAY  —  all blob bboxes (pink/gold/gray) + text zones (green)",
               fill=shared.CYAN, font=shared.FONTS["small"])


# ── Save ──────────────────────────────────────────────────────────────────────
out_path = OUT / "BLOB_PROBE.png"
shared.save(im, out_path)
print(f"\nCanvas  : {out_path}")
print(f"Report  : {report_path}")
print(f"\nDone.  {total_text} text zone(s)  +  {total_blobs} graphic blob(s)  across {len(regions)} containers.")
