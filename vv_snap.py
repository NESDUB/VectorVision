#!/usr/bin/env python3
"""
vv_snap.py  —  Stage 2: Positional Alignment Snapping

Takes the row groups from Stage 1 and applies four snapping passes to
eliminate detection noise and establish the canonical column grid:

  Pass 1 — H snap   : heights within a row that differ by ≤ SNAP_TOL → max value
  Pass 2 — Y snap   : Y edges within a row that differ by ≤ SNAP_TOL → min value
  Pass 3 — X snap   : X edges across ALL rows that differ by ≤ SNAP_TOL → min value
  Pass 4 — W snap   : elements at the same snapped-X column snap their widths → max value

Output:
  out_vv_snap/SNAP_PROBE.png   — overlay: raw (gray) vs snapped (colour)
  out_vv_snap/snap_report.txt  — per-element raw→snapped deltas + column grid

Usage:
  python vv_snap.py <template.png> <content.png> [output_dir]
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
OUT      = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).parent / "out_vv_snap"
OUT.mkdir(parents=True, exist_ok=True)

# ── Detection settings (must match vv_detect.py exactly) ─────────────────────
DIFF_THR      = 10
TEXT_DIFF_THR = 20
MIN_AREA      = 40
MORPH_CLOSE_W = 6
TEXT_PAD      = 4

# ── Stage 1 row grouping (must match vv_group.py) ──────────────────────
ROW_Y_TOL = 10

# ── Stage 2 snap tolerances ───────────────────────────────────────────────────
SNAP_TOL = 4    # px — single tolerance used for all four snap passes
                # (increase if detections drift more than expected)

# ── Text detection ─────────────────────────────────────────────────────────────
try:
    import pytesseract
    _OCR = True
except ImportError:
    _OCR = False

TESS_PSM=11; TESS_UPSCALE=3.0; MIN_WORD_CONF=50
MIN_LINE_H=11; MAX_LINE_H=28; MIN_ALPHA_LEN=3
BG_LUM_INVERT=140; CONTRAST_BOOST=1.8

BG_DARK = (18, 18, 18)


# ─────────────────────────────────────────────────────────────────────────────
# Load images + content bbox per container
# ─────────────────────────────────────────────────────────────────────────────
print(f"\nBlob Snap Probe  |  {TEMPLATE.name}  +  {CONTENT.name}")
print("=" * 62)

img_t, arr_t, regions = shared.detect_regions(TEMPLATE)
img_c = Image.open(CONTENT).convert("RGB")
arr_c = np.array(img_c)

global_diff = np.abs(arr_c.astype(int) - arr_t.astype(int)).max(axis=2).astype(np.uint8)
global_mask = (global_diff > DIFF_THR).astype(np.uint8) * 255

_text_mask = (global_diff > TEXT_DIFF_THR).astype(float)
for r in regions:
    x, y, w, h = r["x"], r["y"], r["w"], r["h"]
    lm = _text_mask[y:y+h, x:x+w]
    cr = np.where(lm.mean(axis=1) >= 0.02)[0]
    cc = np.where(lm.mean(axis=0) >= 0.02)[0]
    if len(cr) and len(cc):
        r["cbx"]=x+int(cc[0]); r["cby"]=y+int(cr[0])
        r["cbw"]=int(cc[-1]-cc[0]+1); r["cbh"]=int(cr[-1]-cr[0]+1)
    else:
        r["cbx"],r["cby"],r["cbw"],r["cbh"] = x,y,w,h


# ─────────────────────────────────────────────────────────────────────────────
# Text + blob detection  (identical to vv_group.py)
# ─────────────────────────────────────────────────────────────────────────────
def _preprocess_for_ocr(crop_pil, bg_lum):
    crop_l = crop_pil.convert("L")
    if bg_lum < BG_LUM_INVERT:
        return Image.fromarray(cv2.adaptiveThreshold(
            np.array(crop_l),255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,61,15))
    return ImageEnhance.Contrast(crop_l).enhance(CONTRAST_BOOST)

def detect_text_zones(container):
    if not _OCR: return []
    cbx,cby,cbw,cbh = container["cbx"],container["cby"],container["cbw"],container["cbh"]
    rm,gm,bm = container["median_rgb"]
    bg_lum = 0.299*rm+0.587*gm+0.114*bm
    all_words=[]
    mid=cbw//2
    tiles=([(0,cbw)] if bg_lum>=BG_LUM_INVERT else [(0,cbw),(mid-20,cbw-(mid-20))])
    for ti,(hx0,hw) in enumerate(tiles):
        hx0=max(0,hx0); hx1=min(cbw,hx0+hw)
        crop_up=img_c.crop((cbx+hx0,cby,cbx+hx1,cby+cbh)).resize(
            (round((hx1-hx0)*TESS_UPSCALE),round(cbh*TESS_UPSCALE)),Image.LANCZOS)
        raw=pytesseract.image_to_data(_preprocess_for_ocr(crop_up,bg_lum),
            config=f"--psm {TESS_PSM} --oem 3",output_type=pytesseract.Output.DICT)
        for i,txt in enumerate(raw["text"]):
            txt=str(txt).strip(); conf=int(raw["conf"][i])
            if not txt or conf<MIN_WORD_CONF: continue
            all_words.append({"text":txt,"conf":conf,
                "x":round(raw["left"][i]/TESS_UPSCALE)+cbx+hx0,
                "y":round(raw["top"][i]/TESS_UPSCALE)+cby,
                "w":round(raw["width"][i]/TESS_UPSCALE),
                "h":round(raw["height"][i]/TESS_UPSCALE),
                "key":(ti,raw["block_num"][i],raw["par_num"][i],raw["line_num"][i])})
    lines={}
    for w in all_words:
        k=w["key"]
        if k not in lines: lines[k]={"words":[],"boxes":[],"confs":[]}
        lines[k]["words"].append(w["text"]); lines[k]["boxes"].append((w["x"],w["y"],w["w"],w["h"]))
        lines[k]["confs"].append(w["conf"])
    dets=[]; seen=[]
    for ln in lines.values():
        wbs=ln["boxes"]
        x1=min(b[0] for b in wbs); y1=min(b[1] for b in wbs)
        x2=max(b[0]+b[2] for b in wbs); y2=max(b[1]+b[3] for b in wbs)
        bw_,bh_=x2-x1,y2-y1
        if bh_<MIN_LINE_H or bh_>MAX_LINE_H: continue
        txt=" ".join(ln["words"])
        if len(re.sub(r'[^A-Za-z0-9]','',txt))<MIN_ALPHA_LEN: continue
        cx,cy=(x1+x2)/2,(y1+y2)/2
        if any(abs(cx-sc[0])<bw_*0.5 and abs(cy-sc[1])<bh_ for sc in seen): continue
        seen.append((cx,cy))
        dets.append({"x":x1,"y":y1,"w":bw_,"h":bh_,"text":txt,
                     "conf":round(sum(ln["confs"])/len(ln["confs"]),1),
                     "word_boxes":wbs,"kind":"text"})
    dets.sort(key=lambda d:(d["y"],d["x"])); return dets

blob_mask = global_mask.copy()
all_text_zones={}
for r in regions:
    tz=detect_text_zones(r); all_text_zones[r["id"]]=tz
    for t in tz:
        y0=max(0,t["y"]-TEXT_PAD); y1=min(blob_mask.shape[0],t["y"]+t["h"]+TEXT_PAD)
        x0=max(0,t["x"]-TEXT_PAD); x1=min(blob_mask.shape[1],t["x"]+t["w"]+TEXT_PAD)
        blob_mask[y0:y1,x0:x1]=0

blobs_by_region={}
for r in regions:
    rx,ry,rw,rh=r["x"],r["y"],r["w"],r["h"]
    rm=blob_mask[ry:ry+rh,rx:rx+rw].copy()
    if MORPH_CLOSE_W>0:
        rm=cv2.morphologyEx(rm,cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT,(MORPH_CLOSE_W,1)))
    num,labels,stats,cents=cv2.connectedComponentsWithStats(rm,connectivity=8)
    blobs=[]
    for i in range(1,num):
        area=int(stats[i,cv2.CC_STAT_AREA])
        if area<MIN_AREA: continue
        bx_=int(stats[i,cv2.CC_STAT_LEFT]); by_=int(stats[i,cv2.CC_STAT_TOP])
        bw_=int(stats[i,cv2.CC_STAT_WIDTH]); bh_=int(stats[i,cv2.CC_STAT_HEIGHT])
        pix=arr_c[ry:ry+rh,rx:rx+rw][labels==i]
        blobs.append({"elem_id":f"{r['id']}.B{len(blobs)+1:02d}","region_id":r["id"],
            "x":rx+bx_,"y":ry+by_,"w":bw_,"h":bh_,"area":area,
            "med_rgb":tuple(int(v) for v in np.median(pix,axis=0)),"kind":"blob"})
    blobs.sort(key=lambda b:(b["y"],b["x"])); blobs_by_region[r["id"]]=blobs

# Row grouping (Stage 1 logic)
def _row_groups(elements, tol=ROW_Y_TOL):
    n=len(elements)
    if n==0: return []
    parent=list(range(n))
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(i,j):
        pi,pj=find(i),find(j)
        if pi!=pj: parent[pi]=pj
    for i in range(n):
        for j in range(i+1,n):
            ei,ej=elements[i],elements[j]
            if min(ei["y"]+ei["h"],ej["y"]+ej["h"]) >= max(ei["y"],ej["y"])-tol:
                union(i,j)
    rows={}
    for i,e in enumerate(elements): rows.setdefault(find(i),[]).append(e)
    return [sorted(row,key=lambda e:e["x"])
            for row in sorted(rows.values(),key=lambda r:min(e["y"] for e in r))]

row_groups=[]
for r in regions:
    elems=blobs_by_region[r["id"]]+all_text_zones[r["id"]]
    for idx,row in enumerate(_row_groups(elems),1):
        tg_id=f"{r['id']}.ROW{idx:02d}"
        for e in row: e["tg_id"]=tg_id
        row_groups.append({"tg_id":tg_id,"region_id":r["id"],"elements":row})

all_elements = [e for g in row_groups for e in g["elements"]]
print(f"  {len(all_elements)} elements across {len(row_groups)} row groups")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: Four snap passes
# ─────────────────────────────────────────────────────────────────────────────

def group_snap(values, tol):
    """
    Group-max snap: values within `tol` of each other → all snap to the max
    of their group.  Identical to the algorithm in vv_build.py.
    Returns {raw_value: snapped_value}.
    """
    groups = []
    for v in sorted(set(values)):
        for g in groups:
            if abs(v - max(g)) <= tol:
                g.append(v); break
        else:
            groups.append([v])
    return {v: max(g) for g in groups for v in g}

def group_snap_min(values, tol):
    """
    Group-min snap: same grouping as group_snap but snaps to the MINIMUM.
    Used for X and Y positions so elements align to the leftmost / topmost
    detected edge rather than nudging right/down.
    """
    groups = []
    for v in sorted(set(values)):
        for g in groups:
            if abs(v - max(g)) <= tol:
                g.append(v); break
        else:
            groups.append([v])
    return {v: min(g) for g in groups for v in g}

# Copy raw values before snapping so we can report deltas
for e in all_elements:
    e["x_raw"]=e["x"]; e["y_raw"]=e["y"]
    e["w_raw"]=e["w"]; e["h_raw"]=e["h"]

# ── Pass 1: H snap (within each row group, max) ───────────────────────────────
for g in row_groups:
    snap = group_snap([e["h"] for e in g["elements"]], SNAP_TOL)
    for e in g["elements"]:
        e["h"] = snap[e["h"]]

# ── Pass 2: Y snap (within each row group, min → align to topmost edge) ───────
for g in row_groups:
    snap = group_snap_min([e["y"] for e in g["elements"]], SNAP_TOL)
    for e in g["elements"]:
        e["y"] = snap[e["y"]]

# ── Pass 3: X snap (globally across all elements, min → align to leftmost) ────
x_snap = group_snap_min([e["x"] for e in all_elements], SNAP_TOL)
for e in all_elements:
    e["x"] = x_snap[e["x"]]

# ── Pass 4: W snap (elements sharing the same snapped-X column → max width) ───
from collections import defaultdict
col_widths = defaultdict(list)
for e in all_elements:
    col_widths[e["x"]].append(e["w"])
col_w_snap = {sx: group_snap(ws, SNAP_TOL) for sx, ws in col_widths.items()}
for e in all_elements:
    e["w"] = col_w_snap[e["x"]][e["w"]]


# ─────────────────────────────────────────────────────────────────────────────
# Build column grid from snapped values
# ─────────────────────────────────────────────────────────────────────────────
# A column = a unique snapped-X value.  Canonical width = the snapped W at that X.
columns = {}   # { snapped_x: { "w": snapped_w, "elements": [...] } }
for e in all_elements:
    sx = e["x"]
    if sx not in columns:
        columns[sx] = {"x": sx, "w": e["w"], "elements": []}
    columns[sx]["elements"].append(e)
    columns[sx]["w"] = max(columns[sx]["w"], e["w"])   # take the max if mixed

sorted_cols = sorted(columns.values(), key=lambda c: c["x"])

# Gaps between consecutive columns (right edge of col N → left edge of col N+1)
for i, col in enumerate(sorted_cols):
    if i + 1 < len(sorted_cols):
        col["gap_to_next"] = sorted_cols[i+1]["x"] - (col["x"] + col["w"])
    else:
        col["gap_to_next"] = None


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────
report = []
def rpt(*a):
    line=" ".join(str(x) for x in a); print(line); report.append(line)

rpt()
rpt("SNAP PROBE REPORT")
rpt(f"Template : {TEMPLATE}")
rpt(f"Content  : {CONTENT}")
rpt(f"SNAP_TOL : {SNAP_TOL}px  (all four passes)")

rpt()
rpt("── COLUMN GRID ──────────────────────────────────────────────")
rpt(f"  {'COL':<6}  {'X':>6}  {'W':>6}  {'GAP→':>6}  {'ELEMENTS':}")
for i, col in enumerate(sorted_cols, 1):
    gap_str = f"{col['gap_to_next']}px" if col["gap_to_next"] is not None else "—"
    elem_ids = ", ".join(e.get("elem_id", "TEXT") for e in col["elements"])
    rpt(f"  COL{i:02d}    {col['x']:>6}  {col['w']:>6}  {gap_str:>7}  {elem_ids}")

rpt()
rpt("── PER-ELEMENT SNAP DELTAS ──────────────────────────────────")

prev_group = None
for g in row_groups:
    if g["tg_id"] != prev_group:
        rpt()
        rpt(f"  {g['tg_id']}")
        prev_group = g["tg_id"]
    for e in g["elements"]:
        dx = e["x"]-e["x_raw"]; dy = e["y"]-e["y_raw"]
        dw = e["w"]-e["w_raw"]; dh = e["h"]-e["h_raw"]
        changed = dx!=0 or dy!=0 or dw!=0 or dh!=0
        delta_str = f"Δx={dx:+d} Δy={dy:+d} Δw={dw:+d} Δh={dh:+d}" if changed else "no change"
        label = e.get("elem_id","TEXT")
        raw_str  = f"({e['x_raw']},{e['y_raw']}) {e['w_raw']}×{e['h_raw']}"
        snap_str = f"({e['x']},{e['y']}) {e['w']}×{e['h']}"
        rpt(f"    {label:12s}  raw={raw_str:<22}  snapped={snap_str:<22}  {delta_str}")

rpt()
rpt("─" * 62)
report_path = OUT / "snap_report.txt"
report_path.write_text("\n".join(report), encoding="utf-8")
print(f"\n  → {report_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Canvas — full-image overlay: raw (gray dashed) + snapped (solid colour)
# ─────────────────────────────────────────────────────────────────────────────

# Colour palette (one per row group — same hue strategy as Stage 1)
def _palette(n):
    cols=[]
    for i in range(n):
        r_,g_,b_=colorsys.hsv_to_rgb(i/max(n,1),0.80,0.95)
        cols.append((int(r_*255),int(g_*255),int(b_*255)))
    return cols

palette   = _palette(len(row_groups))
tg_colour = {g["tg_id"]: palette[i] for i, g in enumerate(row_groups)}

src_w, src_h = img_c.size
CW = 3840
MARGIN = 48

# Two side-by-side panels at 4K width
panel_w = (CW - MARGIN*3) // 2   # left panel (raw) | right panel (snapped)
sc = panel_w / src_w
panel_h = round(src_h * sc)

title_h = 155
legend_h = 80
CH = title_h + panel_h + legend_h + MARGIN*2

im, _ = shared.canvas(
    w=CW, h=CH,
    title    = "SNAP PROBE  —  Stage 2: Positional Alignment Snapping",
    subtitle = (f"SNAP_TOL={SNAP_TOL}px  ·  "
                f"{len(sorted_cols)} column(s) detected  ·  "
                f"Left = raw detections (gray)  ·  Right = snapped (colour)"),
)
draw_main = ImageDraw.Draw(im)

def _make_panel(overlay_fn, label):
    """Render the content image at panel scale with overlay_fn drawing on it."""
    thumb = img_c.resize((panel_w, panel_h), Image.LANCZOS)
    over  = Image.new("RGBA", (panel_w, panel_h), (0,0,0,0))
    od    = ImageDraw.Draw(over)
    overlay_fn(od, sc)
    result = Image.alpha_composite(thumb.convert("RGBA"), over).convert("RGB")
    return result

def draw_raw(od, sc):
    for e in all_elements:
        bx0=round(e["x_raw"]*sc); by0=round(e["y_raw"]*sc)
        bx1=round((e["x_raw"]+e["w_raw"])*sc); by1=round((e["y_raw"]+e["h_raw"])*sc)
        od.rectangle([bx0,by0,bx1,by1], outline=(160,160,160,200), width=2)

def draw_snapped(od, sc):
    # Column guide lines (full-height, subtle)
    for col in sorted_cols:
        lx = round(col["x"] * sc)
        rx = round((col["x"]+col["w"]) * sc)
        od.line([(lx,0),(lx,panel_h)], fill=(255,255,255,40), width=1)
        od.line([(rx,0),(rx,panel_h)], fill=(255,255,255,25), width=1)

    # Snapped bboxes coloured by row group
    for g in row_groups:
        col = tg_colour[g["tg_id"]] + (220,)
        for e in g["elements"]:
            bx0=round(e["x"]*sc); by0=round(e["y"]*sc)
            bx1=round((e["x"]+e["w"])*sc); by1=round((e["y"]+e["h"])*sc)
            od.rectangle([bx0,by0,bx1,by1], outline=col, width=3)

    # Delta arrows: show where elements moved (raw → snapped)
    for e in all_elements:
        dx=e["x"]-e["x_raw"]; dy=e["y"]-e["y_raw"]
        if dx==0 and dy==0: continue
        # Draw a small line from raw centre to snapped centre
        rcx=round((e["x_raw"]+e["w_raw"]/2)*sc); rcy=round((e["y_raw"]+e["h_raw"]/2)*sc)
        scx=round((e["x"]+e["w"]/2)*sc);         scy=round((e["y"]+e["h"]/2)*sc)
        od.line([(rcx,rcy),(scx,scy)], fill=(255,255,100,200), width=2)

panel_raw  = _make_panel(draw_raw,     "RAW DETECTIONS")
panel_snap = _make_panel(draw_snapped, "SNAPPED")

lx = MARGIN
rx = MARGIN*2 + panel_w
ty = title_h

im.paste(panel_raw,  (lx, ty))
im.paste(panel_snap, (rx, ty))

draw_main = ImageDraw.Draw(im)
draw_main.rectangle([lx,ty,lx+panel_w,ty+panel_h], outline=(120,120,120), width=2)
draw_main.text((lx+10, ty+8), "RAW DETECTIONS",
               fill=(160,160,160), font=shared.FONTS["small"])
draw_main.rectangle([rx,ty,rx+panel_w,ty+panel_h], outline=shared.CYAN, width=2)
draw_main.text((rx+10, ty+8), "SNAPPED  (column guides in white)",
               fill=shared.CYAN, font=shared.FONTS["small"])

# ── Legend ─────────────────────────────────────────────────────────────────────
ly = ty + panel_h + 20
lx2 = MARGIN
for g in row_groups:
    col = tg_colour[g["tg_id"]]
    draw_main.rectangle([lx2, ly, lx2+14, ly+14], fill=col)
    draw_main.text((lx2+18, ly), g["tg_id"], fill=col, font=shared.FONTS["small"])
    lx2 += max(130, len(g["tg_id"])*9 + 28)
    if lx2 > CW - MARGIN - 180: lx2=MARGIN; ly+=22

# ── Column grid annotation (below right panel) ─────────────────────────────────
ly2 = ty + panel_h + 20
cx2 = rx
draw_main.text((cx2, ly2), "COLUMN GRID:", fill=shared.CYAN, font=shared.FONTS["small"])
cx2 += 140
for i, col in enumerate(sorted_cols, 1):
    gap_str = f"  +{col['gap_to_next']}gap" if col["gap_to_next"] is not None else ""
    label   = f"COL{i:02d} x={col['x']} w={col['w']}{gap_str}"
    col_colour = (200,200,200)
    draw_main.text((cx2, ly2), label, fill=col_colour, font=shared.FONTS["small"])
    cx2 += max(160, len(label)*8+16)
    if cx2 > CW - MARGIN - 200: cx2=rx+140; ly2+=22


# ── Save ───────────────────────────────────────────────────────────────────────
out_path = OUT / "SNAP_PROBE.png"
shared.save(im, out_path)
print(f"\nCanvas  : {out_path}")
print(f"Report  : {report_path}")
print(f"\nDone.  SNAP_TOL={SNAP_TOL}px  ·  {len(sorted_cols)} column(s)  ·  "
      f"{len(row_groups)} row group(s)")
