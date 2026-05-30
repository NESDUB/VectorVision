#!/usr/bin/env python3
"""
vv_sub_detect.py  —  Sub-Container Detection

For every blob that passes the candidacy threshold (score > 60), identifies
distinct sub-regions within the blob by finding natural segment boundaries
in the horizontal projection profile.

Detection strategy:
  1. Score each blob using the four metrics from vv_sub_analysis.py
  2. For high-scoring blobs, find segment boundaries via the horizontal
     projection profile (sharp column-to-column color transitions).
  3. Merge nearby transitions (within MERGE_DIST px) into single boundaries.
  4. Split blob at boundaries → sub-containers with dominant color + position.
  5. Emit annotated PNG + sub_detect_report.txt

Usage:
  python vv_sub_detect.py <template.png> <content.png> [output_dir]
  python vv_sub_detect.py <template.png> <content.png> <output_dir> <blob_id>

  <blob_id>  —  optional filter, e.g. "R4.B02".  Show only that blob.
"""
from __future__ import annotations
import sys, math
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw

import importlib.util as _ilu
_s = _ilu.spec_from_file_location("shared", Path(__file__).with_name("vv_engine.py"))
shared = _ilu.module_from_spec(_s); _s.loader.exec_module(shared)

# ── CLI ────────────────────────────────────────────────────────────────────────
TEMPLATE  = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/Users/nes/Desktop/MORNE Template.png")
CONTENT   = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/Users/nes/Desktop/MORNE.png")
OUT       = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).parent / "out_vv_sub_detect"
BLOB_FILT = sys.argv[4].upper() if len(sys.argv) > 4 else None
OUT.mkdir(parents=True, exist_ok=True)

# ── Detection settings (must match pipeline) ───────────────────────────────────
DIFF_THR      = 10
MIN_AREA      = 40
MORPH_CLOSE_W = 6

# ── Scoring settings (from vv_sub_analysis.py) ────────────────────────────────
MAX_K           = 8
MIN_CLUSTER_PCT = 0.05
TRANSITION_GRAD = 30
CANNY_LO        = 30
CANNY_HI        = 100
HOUGH_THRESH    = 20
HOUGH_MIN_LEN   = 12
HOUGH_MAX_GAP   = 4

# ── Sub-detection settings ─────────────────────────────────────────────────────
SCORE_THRESHOLD = 60    # blobs scoring above this are candidates
MERGE_DIST      = 8     # merge boundary positions within this many px of each other
MIN_SEG_WIDTH   = 20    # discard sub-regions narrower than this (noise guard)
MIN_BOUNDARY_GRAD = 50  # peak gradient at a boundary group must exceed this to count

# ── Canvas layout ──────────────────────────────────────────────────────────────
CW     = 3840
MARGIN = 48
GUTTER = 20
BODY_Y = 140
TILE_W = 680
TILE_H = 360
COLS   = 4

print(f"\nSub-Container Detection  |  {TEMPLATE.name}  +  {CONTENT.name}")
if BLOB_FILT:
    print(f"  Filter: {BLOB_FILT}")
print("=" * 62)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Detection (identical to vv_layout.py pipeline)
# ─────────────────────────────────────────────────────────────────────────────
img_t, arr_t, regions = shared.detect_regions(TEMPLATE)
img_c  = Image.open(CONTENT).convert("RGB")
arr_c  = np.array(img_c)

global_diff = np.abs(arr_c.astype(int) - arr_t.astype(int)).max(axis=2).astype(np.uint8)
global_mask = (global_diff > DIFF_THR).astype(np.uint8) * 255

blobs_by_region: dict[str, list] = {}
for r in regions:
    rx, ry, rw, rh = r["x"], r["y"], r["w"], r["h"]
    region_mask = global_mask[ry:ry+rh, rx:rx+rw].copy()
    if MORPH_CLOSE_W > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (MORPH_CLOSE_W, 1))
        region_mask = cv2.morphologyEx(region_mask, cv2.MORPH_CLOSE, k)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(region_mask, connectivity=8)
    blobs = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_AREA: continue
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        blobs.append({
            "elem_id":   f"{r['id']}.B{len(blobs)+1:02d}",
            "region_id": r["id"],
            "x": rx+bx, "y": ry+by, "w": bw, "h": bh,
            "area": area,
        })
    blobs.sort(key=lambda b: (b["y"], b["x"]))
    blobs_by_region[r["id"]] = blobs

all_blobs = [b for v in blobs_by_region.values() for b in v]
if BLOB_FILT:
    all_blobs = [b for b in all_blobs if BLOB_FILT in b["elem_id"]]

print(f"  {len(all_blobs)} blobs across {len(regions)} containers")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Scoring metrics (same formulas as vv_sub_analysis.py)
# ─────────────────────────────────────────────────────────────────────────────

def _color_clusters(pixels_rgb: np.ndarray) -> int:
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
        counts  = np.bincount(labels.flatten(), minlength=k)
        dom     = int(np.sum(counts / len(pts) >= MIN_CLUSTER_PCT))
        if prev_inertia is not None and inertia > prev_inertia * 0.85:
            break
        dominant     = dom
        prev_inertia = inertia
    return max(1, dominant)


def _projection(pixels_crop: np.ndarray):
    """Returns (n_sharp_transitions, per_column_mean_rgb, gradient_per_col)."""
    if pixels_crop.shape[1] < 2:
        return 0, np.zeros((1, 3)), np.zeros(1)
    col_means  = pixels_crop.mean(axis=0)                        # (W, 3)
    gradients  = np.abs(np.diff(col_means, axis=0)).sum(axis=1)  # (W-1,)
    n_trans    = int(np.sum(gradients > TRANSITION_GRAD))
    return n_trans, col_means, gradients


def _edge_metrics(gray_crop: np.ndarray):
    if gray_crop.size == 0:
        return 0.0, 0.0
    edges   = cv2.Canny(gray_crop, CANNY_LO, CANNY_HI)
    n_edge  = int(edges.sum() / 255)
    density = n_edge / max(gray_crop.size, 1)
    if n_edge < 10:
        return density, 0.0
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                            threshold=HOUGH_THRESH,
                            minLineLength=HOUGH_MIN_LEN,
                            maxLineGap=HOUGH_MAX_GAP)
    if lines is None:
        return density, 0.0
    line_mask = np.zeros_like(edges)
    for ln in lines:
        x1, y1, x2, y2 = ln[0]
        cv2.line(line_mask, (x1, y1), (x2, y2), 255, 1)
    on_line = int(np.sum((edges > 0) & (line_mask > 0)))
    return density, on_line / max(n_edge, 1)


def _sub_score(n_clusters, n_transitions, edge_density, straight_ratio) -> float:
    c_score = min(100.0, (n_clusters - 1) / 5 * 100)
    t_score = min(100.0, n_transitions / 5 * 100)
    e_score = min(100.0, edge_density * 800)
    s_score = straight_ratio * 100
    return round(0.35 * c_score + 0.30 * t_score + 0.15 * e_score + 0.20 * s_score, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Boundary finding
# ─────────────────────────────────────────────────────────────────────────────

def find_boundaries(gradients: np.ndarray, threshold: float = TRANSITION_GRAD,
                    merge_dist: int = MERGE_DIST) -> list[int]:
    """
    Given per-column L1 gradient values, returns column indices that mark
    segment boundaries.  Nearby peaks are merged (midpoint taken).

    Only boundaries where the peak gradient within the group exceeds
    MIN_BOUNDARY_GRAD are accepted — this filters low-amplitude noise
    (e.g. icon strokes within a solid-colour section) while retaining
    true palette transitions (which have L1 gradients of 80–200+).

    Returns list of boundary column indices (0-based, within the blob crop).
    Boundary at index k means: split between column k and k+1.
    """
    # Peak columns where gradient exceeds detection floor
    peak_cols = np.where(gradients > threshold)[0].tolist()
    if not peak_cols:
        return []

    # Merge clusters of adjacent peak columns
    groups: list[list[int]] = []
    current = [peak_cols[0]]
    for col in peak_cols[1:]:
        if col - current[-1] <= merge_dist:
            current.append(col)
        else:
            groups.append(current)
            current = [col]
    groups.append(current)

    boundaries = []
    blob_w = len(gradients) + 1
    for g in groups:
        midpoint = int(round(sum(g) / len(g)))
        peak_grad = float(gradients[g].max())

        # Drop boundaries at crop edges (blob border, not segment wall)
        if midpoint < MIN_SEG_WIDTH or midpoint > blob_w - MIN_SEG_WIDTH - 1:
            continue

        # Require the peak gradient to be strong enough to be a real transition
        if peak_grad < MIN_BOUNDARY_GRAD:
            continue

        boundaries.append(midpoint)

    return boundaries


def dominant_color(pixels_rgb: np.ndarray) -> tuple[int, int, int]:
    """Median color of the pixel block."""
    if pixels_rgb.size == 0:
        return (128, 128, 128)
    return tuple(int(v) for v in np.median(pixels_rgb.reshape(-1, 3), axis=0))


def split_blob(crop_rgb: np.ndarray, boundaries: list[int]) -> list[dict]:
    """
    Split the blob crop at the given boundary columns.
    Returns a list of sub-region dicts:
      { x_offset, width, height, color_rgb, color_hex }
    x_offset is relative to blob origin.
    """
    h, w = crop_rgb.shape[:2]
    cuts = [0] + [b + 1 for b in boundaries] + [w]
    subs = []
    for i in range(len(cuts) - 1):
        x0, x1 = cuts[i], cuts[i + 1]
        seg_w = x1 - x0
        if seg_w < MIN_SEG_WIDTH:
            continue
        seg_pix = crop_rgb[:, x0:x1]
        color = dominant_color(seg_pix)
        subs.append({
            "index":     i,
            "x_offset":  x0,
            "width":     seg_w,
            "height":    h,
            "color_rgb": color,
            "color_hex": "#{:02x}{:02x}{:02x}".format(*color),
        })
    return subs


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Run detection on every blob
# ─────────────────────────────────────────────────────────────────────────────
candidates = []
skipped    = []

for blob in all_blobs:
    x, y, w, h = blob["x"], blob["y"], blob["w"], blob["h"]
    x0 = max(0, x); y0 = max(0, y)
    x1 = min(arr_c.shape[1], x + w); y1 = min(arr_c.shape[0], y + h)

    crop_rgb  = arr_c[y0:y1, x0:x1]
    crop_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    pixels    = crop_rgb.reshape(-1, 3)

    n_clust                    = _color_clusters(pixels)
    n_trans, col_means, grads  = _projection(crop_rgb)
    e_dens,  s_rat             = _edge_metrics(crop_gray)
    score                      = _sub_score(n_clust, n_trans, e_dens, s_rat)

    entry = {
        **blob,
        "crop_rgb":       crop_rgb,
        "col_means":      col_means,
        "gradients":      grads,
        "n_clusters":     n_clust,
        "n_trans":        n_trans,
        "edge_density":   round(e_dens, 4),
        "straight_ratio": round(s_rat, 3),
        "score":          score,
    }

    if score >= SCORE_THRESHOLD:
        boundaries = find_boundaries(grads)
        subs       = split_blob(crop_rgb, boundaries)
        entry["boundaries"] = boundaries
        entry["sub_regions"] = subs
        candidates.append(entry)
        flag = "CANDIDATE"
    else:
        entry["boundaries"]  = []
        entry["sub_regions"] = []
        skipped.append(entry)
        flag = "skip"

    print(f"  {blob['elem_id']:<14} score={score:5.1f}  {flag}"
          + (f"  → {len(entry['sub_regions'])} sub-regions  "
             f"boundaries={entry['boundaries']}" if score >= SCORE_THRESHOLD else ""))

print(f"\n  Candidates: {len(candidates)}  |  Below threshold: {len(skipped)}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Text report
# ─────────────────────────────────────────────────────────────────────────────
all_results = sorted(candidates + skipped, key=lambda r: r["score"], reverse=True)

report_lines = [
    "SUB-CONTAINER DETECTION REPORT",
    f"Template  : {TEMPLATE}",
    f"Content   : {CONTENT}",
    f"Threshold : {SCORE_THRESHOLD}",
    f"Blobs     : {len(all_results)}",
    f"Candidates: {len(candidates)}",
    "",
]

if candidates:
    report_lines += ["── CANDIDATES ─────────────────────────────────────────", ""]
    for r in sorted(candidates, key=lambda r: r["score"], reverse=True):
        report_lines.append(f"  {r['elem_id']}  score={r['score']}  "
                            f"({r['w']}×{r['h']}px)")
        report_lines.append(f"    clusters={r['n_clusters']}  trans={r['n_trans']}  "
                            f"edge={r['edge_density']}  straight={r['straight_ratio']}")
        report_lines.append(f"    boundaries: {r['boundaries']}")
        for s in r["sub_regions"]:
            report_lines.append(
                f"    S{s['index']+1:02d}  x_off={s['x_offset']:4d}  w={s['width']:4d}px  "
                f"color={s['color_hex']}  rgb={s['color_rgb']}")
        report_lines.append("")

if skipped:
    report_lines += ["── BELOW THRESHOLD ────────────────────────────────────", ""]
    for r in sorted(skipped, key=lambda r: r["score"], reverse=True):
        report_lines.append(f"  {r['elem_id']}  score={r['score']}  "
                            f"({r['w']}×{r['h']}px)")

report_path = OUT / "sub_detect_report.txt"
report_path.write_text("\n".join(report_lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Visual canvas
# ─────────────────────────────────────────────────────────────────────────────
def _canvas_height():
    rows = math.ceil(len(all_results) / COLS)
    return BODY_Y + rows * (TILE_H + GUTTER) + MARGIN

CH = _canvas_height()
im, _ = shared.canvas(
    w        = CW,
    h        = CH,
    title    = "SUB-CONTAINER DETECTION  —  Boundary Segmentation Results",
    subtitle = (f"{len(all_results)} blobs  ·  threshold={SCORE_THRESHOLD}  ·  "
                f"{len(candidates)} candidates  ·  {len(skipped)} below threshold"),
)
draw = ImageDraw.Draw(im)

try:
    from PIL import ImageFont
    font_sm = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 11)
    font_xs = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 9)
    font_xl = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14)
    font_md = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 12)
except Exception:
    font_sm = ImageDraw.ImageDraw.getfont()
    font_xs = font_sm; font_xl = font_sm; font_md = font_sm

COLOR_CANDIDATE = (80, 220, 100)
COLOR_SKIP      = (100, 100, 100)
SEG_COLORS = [
    (255,  80,  80), (80, 200, 255), (255, 200,  60),
    (160, 100, 255), (80, 255, 160), (255, 140,  60),
    (200, 200, 200), (255, 255,  80),
]

for i, r in enumerate(all_results):
    col_i = i % COLS
    row_i = i // COLS
    cx = MARGIN + col_i * (TILE_W + GUTTER)
    cy = BODY_Y  + row_i * (TILE_H + GUTTER)

    is_cand = r["score"] >= SCORE_THRESHOLD
    border  = COLOR_CANDIDATE if is_cand else COLOR_SKIP

    draw.rectangle([cx, cy, cx+TILE_W, cy+TILE_H], fill=(20, 20, 20))
    draw.rectangle([cx, cy, cx+TILE_W, cy+TILE_H], outline=border, width=2)

    # Score badge
    draw.rectangle([cx, cy, cx+60, cy+26], fill=border)
    draw.text((cx+6, cy+5), f"{r['score']:.0f}", fill=(0,0,0), font=font_xl)
    draw.text((cx+68, cy+6),  r["elem_id"],            fill=border,        font=font_sm)
    draw.text((cx+68, cy+20), f"{r['w']}×{r['h']}px", fill=(80,80,80),    font=font_xs)

    # Thumbnail
    crop = r["crop_rgb"]
    THUMB_W = TILE_W - 20
    THUMB_H = 80
    if crop.size > 0:
        crop_pil = Image.fromarray(crop.astype(np.uint8))
        crop_pil.thumbnail((THUMB_W, THUMB_H), Image.LANCZOS)
        tw, th = crop_pil.size
        tx = cx + 10 + (THUMB_W - tw) // 2
        ty = cy + 38
        im.paste(crop_pil, (tx, ty))
        draw.rectangle([tx-1, ty-1, tx+tw+1, ty+th+1], outline=(50,50,50), width=1)

        # Overlay boundary lines on thumbnail
        if is_cand and r["boundaries"]:
            scale = tw / max(r["w"], 1)
            for bi, b in enumerate(r["boundaries"]):
                bx_thumb = tx + int(b * scale)
                draw.line([(bx_thumb, ty), (bx_thumb, ty+th)],
                          fill=(255, 255, 0), width=1)

    # Sub-region color swatches
    swatch_y = cy + 130
    if is_cand and r["sub_regions"]:
        subs      = r["sub_regions"]
        total_w   = TILE_W - 20
        # Scale sub-region widths proportionally to total blob width
        blob_w    = max(r["w"], 1)
        for si, s in enumerate(subs):
            sw  = max(4, int(s["width"] / blob_w * total_w))
            sx  = cx + 10 + int(s["x_offset"] / blob_w * total_w)
            col = s["color_rgb"]
            # Swatch bar
            draw.rectangle([sx, swatch_y, sx+sw-2, swatch_y+22], fill=col)
            # Segment border overlay (thin colored line)
            seg_col = SEG_COLORS[si % len(SEG_COLORS)]
            draw.rectangle([sx, swatch_y, sx+sw-2, swatch_y+22],
                           outline=seg_col, width=1)
            # Hex label (if wide enough)
            if sw > 40:
                luma = 0.299*col[0] + 0.587*col[1] + 0.114*col[2]
                text_col = (0,0,0) if luma > 128 else (255,255,255)
                draw.text((sx+3, swatch_y+6), s["color_hex"], fill=text_col, font=font_xs)
        swatch_y += 30

    # Projection sparkline
    proj   = r["col_means"]
    grads  = r["gradients"]
    if len(proj) > 1:
        py_base = cy + TILE_H - 100
        py_h    = 50
        spark_w = TILE_W - 20

        # Gradient curve (yellow) — shows where transitions are
        gmax = max(float(grads.max()), 1)
        g_pts = []
        for xi, gv in enumerate(grads):
            px = cx + 10 + int(xi / len(grads) * spark_w)
            py = py_base + py_h - int(gv / gmax * py_h)
            g_pts.append((px, py))
        if len(g_pts) > 1:
            draw.line(g_pts, fill=(255, 220, 50), width=1)

        # Threshold line
        ty_line = py_base + py_h - int(min(TRANSITION_GRAD, gmax) / gmax * py_h)
        draw.line([(cx+10, ty_line), (cx+10+spark_w, ty_line)],
                  fill=(100, 100, 100), width=1)

        # Boundary markers on sparkline
        if is_cand:
            for b in r["boundaries"]:
                bx_sp = cx + 10 + int(b / max(len(grads), 1) * spark_w)
                draw.line([(bx_sp, py_base), (bx_sp, py_base+py_h)],
                          fill=(255, 255, 0), width=1)

        draw.text((cx+10, py_base-14), "projection gradient  (yellow=L1 grad, dashed=threshold)",
                  fill=(60,60,60), font=font_xs)

    # Metrics row
    my  = cy + TILE_H - 38
    mxs = [
        (f"clusters={r['n_clusters']}",         r["n_clusters"] / MAX_K),
        (f"trans={r['n_trans']}",                min(r["n_trans"] / 8, 1.0)),
        (f"edge={r['edge_density']:.3f}",        min(r["edge_density"] / 0.12, 1.0)),
        (f"straight={r['straight_ratio']:.2f}",  r["straight_ratio"]),
    ]
    bar_w = (TILE_W - 20) // len(mxs)
    for mi, (label, frac) in enumerate(mxs):
        bx = cx + 10 + mi * bar_w
        draw.rectangle([bx, my, bx+bar_w-8, my+8], fill=(35,35,35))
        fw = int((bar_w-8) * frac)
        if fw > 0:
            draw.rectangle([bx, my, bx+fw, my+8], fill=border)
        draw.text((bx, my+11), label, fill=(110,110,110), font=font_xs)

    # n_subs label (candidates only)
    if is_cand and r["sub_regions"]:
        n = len(r["sub_regions"])
        draw.text((cx + TILE_W - 90, cy + 6),
                  f"{n} sub-region{'s' if n != 1 else ''}",
                  fill=COLOR_CANDIDATE, font=font_xs)

canvas_path = OUT / "SUB_DETECT.png"
shared.save(im, canvas_path)

print(f"\n  → {canvas_path}")
print(f"  → {report_path}")
print(f"\nDone.  {len(candidates)} sub-container candidate(s) detected.")
