#!/usr/bin/env python3
"""
vv_sub_analysis.py  —  Sub-Container Detection Analysis Probe

For every detected blob, computes four metrics to determine whether the
blob contains distinct sub-regions worth splitting into sub-containers:

  1. COLOR CLUSTERS      — how many dominant colors exist inside the blob
                           (k-means up to k=8, elbow method)
  2. PROJECTION PROFILE  — horizontal color sweep per column; counts sharp
                           transitions (step-function plateaus vs. organic noise)
  3. EDGE DENSITY        — Canny edges within the blob bbox; fraction of pixels
                           that are edge pixels
  4. STRAIGHT LINE RATIO — Hough transform on internal edges; fraction of edge
                           pixels that belong to long straight lines
                           (segment walls are straight; letterform edges are curved)

Each blob gets a SUB-SCORE (0–100) derived from these four metrics.
High score → strong candidate for sub-container splitting.
Low score  → monolithic element, leave alone.

Output:
  out_vv_sub_analysis/SUB_ANALYSIS.png  — visual report for every blob
  out_vv_sub_analysis/sub_report.txt    — ranked metric table

Usage:
  python vv_sub_analysis.py <template.png> <content.png> [output_dir]
"""
from __future__ import annotations
import sys, re, colorsys, math
from collections import defaultdict
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageEnhance

import importlib.util as _ilu
_s = _ilu.spec_from_file_location("shared", Path(__file__).with_name("vv_engine.py"))
shared = _ilu.module_from_spec(_s); _s.loader.exec_module(shared)

TEMPLATE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/Users/nes/Desktop/MORNE Template.png")
CONTENT  = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/Users/nes/Desktop/MORNE.png")
OUT      = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).parent / "out_vv_sub_analysis"
OUT.mkdir(parents=True, exist_ok=True)

# ── Detection settings (match pipeline exactly) ───────────────────────────────
DIFF_THR      = 10
TEXT_DIFF_THR = 20
MIN_AREA      = 40
MORPH_CLOSE_W = 6
TEXT_PAD      = 4
ROW_Y_TOL     = 10
SNAP_TOL      = 4

# ── Analysis settings ─────────────────────────────────────────────────────────
MAX_K            = 8      # max color clusters to try
MIN_CLUSTER_PCT  = 0.05   # cluster must own ≥ 5% of pixels to count as dominant
TRANSITION_GRAD  = 30     # per-channel gradient magnitude to count as a sharp transition
CANNY_LO         = 30
CANNY_HI         = 100
HOUGH_THRESH     = 20     # minimum votes for a Hough line to count
HOUGH_MIN_LEN    = 12     # minimum line length (px)
HOUGH_MAX_GAP    = 4      # maximum gap to bridge in a line

# ── Canvas layout ─────────────────────────────────────────────────────────────
CW        = 3840
MARGIN    = 48
GUTTER    = 16
BODY_Y    = 160
TILE_W    = 560
TILE_H    = 320
COLS      = 4
BG_DARK   = (14, 14, 14)

print(f"\nSub-Container Analysis  |  {TEMPLATE.name}  +  {CONTENT.name}")
print("=" * 62)


# ─────────────────────────────────────────────────────────────────────────────
# Detection (identical to vv_layout.py pipeline)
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

# ── Blob detection only (skip OCR for analysis speed) ─────────────────────────
blob_mask = global_mask.copy()
blobs_by_region: dict[str, list] = {}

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

all_blobs = [b for v in blobs_by_region.values() for b in v]
print(f"  {len(all_blobs)} blobs across {len(regions)} containers")


# ─────────────────────────────────────────────────────────────────────────────
# Analysis functions
# ─────────────────────────────────────────────────────────────────────────────

def color_clusters(pixels_rgb: np.ndarray) -> int:
    """
    K-means up to MAX_K. Returns the number of dominant clusters
    (each owning ≥ MIN_CLUSTER_PCT of pixels). Uses the elbow in
    inertia to cap at the natural cluster count.
    """
    if len(pixels_rgb) < 20:
        return 1
    pts = pixels_rgb.astype(np.float32)
    prev_inertia = None
    dominant = 1
    for k in range(1, MAX_K + 1):
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(
            pts, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        inertia = float(np.sum((pts - centers[labels.flatten()]) ** 2))
        # Count clusters that own ≥ MIN_CLUSTER_PCT
        counts = np.bincount(labels.flatten(), minlength=k)
        dom = int(np.sum(counts / len(pts) >= MIN_CLUSTER_PCT))
        # Elbow: if inertia drop < 15% vs prev, stop
        if prev_inertia is not None and inertia > prev_inertia * 0.85:
            break
        dominant = dom
        prev_inertia = inertia
    return max(1, dominant)


def projection_transitions(pixels_crop: np.ndarray) -> tuple[int, np.ndarray]:
    """
    Horizontal color projection: mean RGB per column.
    Returns (n_sharp_transitions, per_column_mean_rgb).
    A sharp transition is a column where the L1 gradient between
    adjacent column-means exceeds TRANSITION_GRAD.
    """
    if pixels_crop.shape[1] < 2:
        return 0, np.zeros((1, 3))
    col_means = pixels_crop.mean(axis=0)          # (W, 3)
    gradients  = np.abs(np.diff(col_means, axis=0)).sum(axis=1)  # (W-1,)
    n_trans    = int(np.sum(gradients > TRANSITION_GRAD))
    return n_trans, col_means


def edge_metrics(gray_crop: np.ndarray) -> tuple[float, float]:
    """
    Canny edge density and straight-line ratio via probabilistic Hough.
    Returns (edge_density, straight_ratio).
      edge_density   = edge_pixels / total_pixels
      straight_ratio = pixels_on_hough_lines / edge_pixels  (0 if no edges)
    """
    if gray_crop.size == 0:
        return 0.0, 0.0

    edges = cv2.Canny(gray_crop, CANNY_LO, CANNY_HI)
    n_edge = int(edges.sum() / 255)
    total  = gray_crop.size
    density = n_edge / max(total, 1)

    if n_edge < 10:
        return density, 0.0

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold  = HOUGH_THRESH,
        minLineLength = HOUGH_MIN_LEN,
        maxLineGap    = HOUGH_MAX_GAP,
    )

    if lines is None:
        return density, 0.0

    # Count pixels covered by detected lines
    line_mask = np.zeros_like(edges)
    for ln in lines:
        x1, y1, x2, y2 = ln[0]
        cv2.line(line_mask, (x1, y1), (x2, y2), 255, 1)

    on_line = int(np.sum((edges > 0) & (line_mask > 0)))
    straight_ratio = on_line / max(n_edge, 1)
    return density, straight_ratio


def sub_score(n_clusters: int, n_transitions: int,
              edge_density: float, straight_ratio: float) -> float:
    """
    Composite 0–100 score. Higher = stronger sub-container candidate.

    Weights chosen so that R4.B02-style elements score > 60
    and monolithic letterforms score < 30.
    """
    # Cluster score: 1 cluster = 0, 6+ clusters = 100
    c_score = min(100.0, (n_clusters - 1) / 5 * 100)
    # Transition score: 0 transitions = 0, 6+ = 100
    t_score = min(100.0, n_transitions / 5 * 100)
    # Edge density: very low (solid fill) or very high (complex shape) both bad
    # Sweet spot is moderate density with mostly straight lines
    e_score = min(100.0, edge_density * 800)   # 0.05 density → 40
    s_score = straight_ratio * 100              # straight_ratio → 0–100

    # Weighted average
    score = 0.35 * c_score + 0.30 * t_score + 0.15 * e_score + 0.20 * s_score
    return round(score, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Run analysis on every blob
# ─────────────────────────────────────────────────────────────────────────────
results = []

for blob in all_blobs:
    x, y, w, h = blob["x"], blob["y"], blob["w"], blob["h"]
    # Clamp
    x0 = max(0, x); y0 = max(0, y)
    x1 = min(arr_c.shape[1], x+w); y1 = min(arr_c.shape[0], y+h)

    crop_rgb  = arr_c[y0:y1, x0:x1]           # (H, W, 3)
    crop_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    pixels    = crop_rgb.reshape(-1, 3)

    n_clust        = color_clusters(pixels)
    n_trans, proj  = projection_transitions(crop_rgb)
    e_dens, s_rat  = edge_metrics(crop_gray)
    score          = sub_score(n_clust, n_trans, e_dens, s_rat)

    results.append({
        **blob,
        "crop_rgb":    crop_rgb,
        "crop_gray":   crop_gray,
        "projection":  proj,
        "n_clusters":  n_clust,
        "n_trans":     n_trans,
        "edge_density": round(e_dens, 4),
        "straight_ratio": round(s_rat, 3),
        "score":       score,
    })
    print(f"  {blob['elem_id']:<14} clusters={n_clust}  trans={n_trans:2d}  "
          f"edge={e_dens:.3f}  straight={s_rat:.2f}  → score={score:5.1f}")

results.sort(key=lambda r: r["score"], reverse=True)
print(f"\n  Highest score: {results[0]['elem_id']} ({results[0]['score']})")
print(f"  Lowest  score: {results[-1]['elem_id']} ({results[-1]['score']})")


# ─────────────────────────────────────────────────────────────────────────────
# Text report
# ─────────────────────────────────────────────────────────────────────────────
report_lines = [
    "SUB-CONTAINER ANALYSIS REPORT",
    f"Template : {TEMPLATE}",
    f"Content  : {CONTENT}",
    f"Blobs    : {len(results)}",
    "",
    f"{'RANK':<5} {'ID':<14} {'SCORE':>6} {'CLUSTERS':>9} {'TRANS':>6} "
    f"{'EDGE_D':>7} {'STRAIGHT':>9} {'W×H':>12}",
    "─" * 72,
]
for rank, r in enumerate(results, 1):
    report_lines.append(
        f"{rank:<5} {r['elem_id']:<14} {r['score']:>6.1f} {r['n_clusters']:>9} "
        f"{r['n_trans']:>6} {r['edge_density']:>7.4f} {r['straight_ratio']:>9.3f} "
        f"{r['w']}×{r['h']:>4}"
    )
report_lines += [
    "",
    "INTERPRETATION",
    "  score > 60  →  strong sub-container candidate (multiple distinct regions)",
    "  score 30-60 →  ambiguous; inspect visually",
    "  score < 30  →  monolithic element, do not sub-divide",
    "",
    "METRICS",
    "  clusters     = dominant k-means color clusters (≥5% of pixels each)",
    "  trans        = sharp horizontal color transitions (L1 gradient > 30)",
    "  edge_density = Canny edge pixels / total pixels",
    "  straight     = fraction of edge pixels on Hough straight lines",
    "  score        = 0.35×clusters + 0.30×transitions + 0.15×edge + 0.20×straight  (0–100)",
]
report_path = OUT / "sub_report.txt"
report_path.write_text("\n".join(report_lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Visual canvas
# ─────────────────────────────────────────────────────────────────────────────
def _sim_height():
    rows = math.ceil(len(results) / COLS)
    return BODY_Y + rows * (TILE_H + GUTTER) + MARGIN

CH = _sim_height()
im, _ = shared.canvas(
    w = CW, h = CH,
    title    = "SUB-CONTAINER ANALYSIS  —  Blob Divisibility Scoring",
    subtitle = (f"{len(results)} blobs  ·  metrics: color clusters · projection transitions · "
                f"edge density · straight-line ratio  ·  score > 60 = split candidate"),
)
draw = ImageDraw.Draw(im)

SCORE_HIGH = (80, 220, 100)   # green
SCORE_MID  = (255, 200, 60)   # amber
SCORE_LOW  = (160, 160, 160)  # grey

def score_color(s):
    if s >= 60: return SCORE_HIGH
    if s >= 30: return SCORE_MID
    return SCORE_LOW

try:
    from PIL import ImageFont
    font_sm = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 11)
    font_xs = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 9)
    font_xl = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14)
except Exception:
    font_sm = ImageFont.load_default()
    font_xs = font_sm; font_xl = font_sm

for i, r in enumerate(results):
    col_i = i % COLS
    row_i = i // COLS
    cx = MARGIN + col_i * (TILE_W + GUTTER)
    cy = BODY_Y + row_i * (TILE_H + GUTTER)

    sc    = score_color(r["score"])
    # ── Cell background ───────────────────────────────────────────
    draw.rectangle([cx, cy, cx+TILE_W, cy+TILE_H], fill=(20, 20, 20))
    draw.rectangle([cx, cy, cx+TILE_W, cy+TILE_H], outline=sc, width=2)

    # ── Score badge ───────────────────────────────────────────────
    badge = f"{r['score']:.0f}"
    draw.rectangle([cx, cy, cx+54, cy+26], fill=sc)
    draw.text((cx+6, cy+5), badge, fill=(0,0,0), font=font_xl)

    # ── Element ID + dims ─────────────────────────────────────────
    draw.text((cx+62, cy+6),  r["elem_id"],             fill=sc,          font=font_sm)
    draw.text((cx+62, cy+20), f"{r['w']}×{r['h']}px",  fill=(100,100,100), font=font_xs)

    # ── Metric bar row ────────────────────────────────────────────
    my = cy + 36
    metrics = [
        (f"clusters={r['n_clusters']}",        r["n_clusters"] / MAX_K),
        (f"trans={r['n_trans']}",               min(r["n_trans"] / 8, 1.0)),
        (f"edge={r['edge_density']:.3f}",       min(r["edge_density"] / 0.12, 1.0)),
        (f"straight={r['straight_ratio']:.2f}", r["straight_ratio"]),
    ]
    bar_w = (TILE_W - 20) // len(metrics)
    for mi, (label, frac) in enumerate(metrics):
        bx = cx + 10 + mi * bar_w
        # Background track
        draw.rectangle([bx, my, bx+bar_w-8, my+10], fill=(40,40,40))
        # Fill
        fw = int((bar_w-8) * frac)
        if fw > 0:
            draw.rectangle([bx, my, bx+fw, my+10], fill=sc)
        draw.text((bx, my+13), label, fill=(140,140,140), font=font_xs)

    # ── Crop thumbnail ────────────────────────────────────────────
    crop = r["crop_rgb"]
    if crop.size > 0:
        crop_pil = Image.fromarray(crop.astype(np.uint8))
        thumb_w = TILE_W - 20
        thumb_h = min(80, TILE_H - 140)
        crop_pil.thumbnail((thumb_w, thumb_h), Image.LANCZOS)
        tw, th = crop_pil.size
        tx = cx + 10 + (thumb_w - tw) // 2
        ty = cy + 70
        im.paste(crop_pil, (tx, ty))
        draw.rectangle([tx-1, ty-1, tx+tw+1, ty+th+1], outline=(50,50,50), width=1)

    # ── Projection profile (horizontal sweep sparkline) ──────────
    proj   = r["projection"]
    if len(proj) > 1:
        py_base = cy + TILE_H - 80
        py_h    = 60
        spark_w = TILE_W - 20
        # Draw each channel (R G B) as a sparkline
        for ch, col in enumerate([(180,60,60),(60,160,60),(60,80,200)]):
            vals = proj[:, ch]
            vmin, vmax = vals.min(), max(vals.max(), vals.min()+1)
            pts = []
            for xi, v in enumerate(vals):
                px = cx + 10 + int(xi / len(vals) * spark_w)
                py = py_base + py_h - int((v - vmin) / (vmax - vmin) * py_h)
                pts.append((px, py))
            if len(pts) > 1:
                draw.line(pts, fill=col, width=1)
        draw.text((cx+10, py_base - 14), "horizontal projection (R·G·B)", fill=(60,60,60), font=font_xs)

    # ── Edge overlay thumbnail ────────────────────────────────────
    gray = r["crop_gray"]
    if gray.size > 0:
        edges_raw = cv2.Canny(gray, CANNY_LO, CANNY_HI)
        edge_pil  = Image.fromarray(edges_raw)
        ex_w = min(100, TILE_W // 5)
        ex_h = min(60,  TILE_H // 4)
        edge_pil.thumbnail((ex_w, ex_h), Image.LANCZOS)
        ew, eh = edge_pil.size
        ex = cx + TILE_W - ew - 10
        ey = cy + 70
        im.paste(edge_pil, (ex, ey))
        draw.rectangle([ex-1, ey-1, ex+ew+1, ey+eh+1], outline=(60,60,60), width=1)
        draw.text((ex, ey-12), "edges", fill=(60,60,60), font=font_xs)

canvas_path = OUT / "SUB_ANALYSIS.png"
shared.save(im, canvas_path)

print(f"\n  → {canvas_path}")
print(f"  → {report_path}")
print(f"\nDone.  Top candidate: {results[0]['elem_id']} (score={results[0]['score']})")
