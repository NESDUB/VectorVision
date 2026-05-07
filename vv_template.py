#!/usr/bin/env python3
"""
VectorVision — Synthetic Template Generator

Derives a clean background template from a single content image using
bidirectional edge-strip cross-projection.

Algorithm:
  1. Find the content boundary (leftmost / rightmost non-black columns globally).

  2. Sample the LEFT and RIGHT margin strips (the outer ~15px inside the content
     boundary). Letters never reach this zone — it's the padding area.
     → This gives a clean per-row vertical color profile (Y-axis bands).

  3. Cluster consecutive rows by Lab color proximity → candidate Y bands.

  4. For each Y band, sample the TOP and BOTTOM row strips (outer ~15 rows of
     the band) to find the horizontal extent and validate the color.
     Letters never reach the very top/bottom rows of a container — that's
     the vertical padding zone.
     → This gives the X extent of each container.

  5. CROSS-VALIDATE: a container is confirmed only when the color from the
     vertical margin scan (step 2) matches the color from the horizontal
     top/bottom scan (step 4) within Lab threshold. Containers that fail
     this check are dropped as noise.

  6. Reconstruct: fill each confirmed container rect with its canonical color
     on a black canvas.

Output:
  synthetic_template.png  — clean reconstructed background template
  TEMPLATE_GEN_BOARD.png  — 4K evidence board showing all detection steps

Usage:
  python vv_template.py <content.png> [output_dir]
"""

import sys, math
import numpy as np
import cv2
from pathlib import Path
from PIL import Image, ImageDraw
from importlib.util import spec_from_file_location, module_from_spec

_s = spec_from_file_location("shared", Path(__file__).with_name("vv_engine.py"))
shared = module_from_spec(_s); _s.loader.exec_module(shared)

CONTENT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/Users/nes/Desktop/MORNE.png")
OUT     = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out")
OUT.mkdir(parents=True, exist_ok=True)

print("VectorVision — Synthetic Template Generator")
print(f"  Content : {CONTENT}\n")

# ── Parameters ────────────────────────────────────────────────────────────────

BG_THRESH     = 20    # max channel → counts as black / outer background
MARGIN_W      = 15    # px to sample from each inner edge (left/right margin strip)
STRIP_H       = 15    # rows to sample from top/bottom of each band
LAB_CLOSE     = 10.0  # Lab distance: same container color
MIN_BAND_H    = 20    # drop bands thinner than this
CROSS_VAL_THR = 14.0  # Lab distance: vertical-scan vs horizontal-scan must agree


# ── Helpers ────────────────────────────────────────────────────────────────────

def rgb_to_lab(rgb):
    px = np.array([[list(rgb)]], dtype=np.uint8)
    return cv2.cvtColor(px, cv2.COLOR_RGB2LAB)[0, 0].astype(float)

def lab_dist(a, b):
    return float(np.linalg.norm(np.array(a, dtype=float) - np.array(b, dtype=float)))

def median_rgb(pixels):
    """Median color of a set of (N,3) uint8 pixels. Returns tuple or None."""
    if len(pixels) == 0:
        return None
    return tuple(int(v) for v in np.median(pixels.reshape(-1, 3), axis=0))

def strip_median(arr2d_rgb, bg_thresh=BG_THRESH):
    """Median of all non-black pixels in a (H,W,3) crop. Returns tuple or None."""
    px = arr2d_rgb.reshape(-1, 3)
    fg = px[px.max(axis=1) > bg_thresh]
    return median_rgb(fg) if len(fg) > 4 else None


# ── Load ───────────────────────────────────────────────────────────────────────

img = Image.open(CONTENT).convert("RGB")
arr = np.array(img, dtype=np.uint8)
H, W = arr.shape[:2]
print(f"  {W}×{H}px")


# ── Step 1: content boundary ───────────────────────────────────────────────────
# Find the outermost non-black column on each side — that's where the
# containers start (inside the black outer margin).

col_fg    = (arr.max(axis=2) > BG_THRESH).any(axis=0)   # (W,) bool
cx_left   = int(np.where(col_fg)[0][0])
cx_right  = int(np.where(col_fg)[0][-1])
print(f"  Content boundary: x={cx_left} … {cx_right}  (width {cx_right-cx_left+1}px)")


# ── Step 2: vertical scan — left+right margin strips → per-row color ──────────
# Sample the inner MARGIN_W columns on each side. This is the padding zone:
# text and graphics never reach within MARGIN_W px of the container edge.
# → Result: a clean per-row color map (None = black gap between containers).

left_strip  = arr[:, cx_left  : cx_left  + MARGIN_W]     # (H, MARGIN_W, 3)
right_strip = arr[:, cx_right - MARGIN_W + 1 : cx_right + 1]  # (H, MARGIN_W, 3)

row_v_color = []   # per-row color from vertical margin scan
for y in range(H):
    L = left_strip[y];  R = right_strip[y]
    fg = np.concatenate([
        L[L.max(axis=1) > BG_THRESH],
        R[R.max(axis=1) > BG_THRESH],
    ])
    row_v_color.append(median_rgb(fg) if len(fg) >= 4 else None)

print(f"  Vertical scan — non-null rows: {sum(1 for c in row_v_color if c)}/{H}")


# ── Step 3: cluster rows → Y bands ────────────────────────────────────────────
# Walk down the rows; extend the current band while the color stays Lab-close.
# None rows break bands (they're the black gaps between containers).

def cluster_rows(row_colors, lab_thr, min_h):
    bands = []
    cur   = None
    for y, col in enumerate(row_colors):
        if col is None:
            if cur: bands.append(cur); cur = None
            continue
        if cur is None:
            cur = {"y0": y, "y1": y, "colors": [col]}
        else:
            if lab_dist(rgb_to_lab(cur["colors"][-1]), rgb_to_lab(col)) < lab_thr:
                cur["y1"] = y; cur["colors"].append(col)
            else:
                bands.append(cur)
                cur = {"y0": y, "y1": y, "colors": [col]}
    if cur: bands.append(cur)
    return [b for b in bands if (b["y1"] - b["y0"] + 1) >= min_h]

v_bands = cluster_rows(row_v_color, LAB_CLOSE, MIN_BAND_H)

# Canonical color per band = median of all sampled row-colors
for b in v_bands:
    rc = np.array(b["colors"], dtype=float)
    b["v_color"] = tuple(int(v) for v in np.median(rc, axis=0))
    b["h"]       = b["y1"] - b["y0"] + 1

print(f"\n  Y bands from vertical scan ({len(v_bands)}):")
for i, b in enumerate(v_bands):
    c = b["v_color"]
    print(f"    Band {i+1}  y={b['y0']}–{b['y1']}  h={b['h']}px  "
          f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}")


# ── Step 4: horizontal scan — top+bottom strips → X extents + color ───────────
# For each Y band, sample its TOP and BOTTOM row strips.
# These are the inner vertical-padding zones (above/below the text).
# → Confirms the background color and gives us the X extent.

print(f"\n  Horizontal cross-validation:")
containers = []

for b in v_bands:
    y0, y1 = b["y0"], b["y1"]
    sh     = min(STRIP_H, (y1 - y0 + 1) // 3)   # don't exceed 1/3 of band height

    top_strip = arr[y0 : y0 + sh, cx_left : cx_right + 1]
    bot_strip = arr[y1 - sh + 1 : y1 + 1, cx_left : cx_right + 1]

    h_color = strip_median(np.concatenate([top_strip, bot_strip], axis=0))
    if h_color is None:
        print(f"    Band y={y0}–{y1}  ✗  no horizontal color signal")
        continue

    # X extent: leftmost/rightmost non-black column in top+bottom strips
    combined = np.concatenate([top_strip, bot_strip], axis=0)
    col_fg_b = (combined.max(axis=2) > BG_THRESH).any(axis=0)
    x_cols   = np.where(col_fg_b)[0]
    if not len(x_cols):
        print(f"    Band y={y0}–{y1}  ✗  no horizontal extent found")
        continue
    x0, x1 = int(x_cols[0]) + cx_left, int(x_cols[-1]) + cx_left

    # Cross-validation: vertical color vs horizontal color must agree
    dist = lab_dist(rgb_to_lab(b["v_color"]), rgb_to_lab(h_color))
    passed = dist <= CROSS_VAL_THR

    vc, hc = b["v_color"], h_color
    print(f"    Band y={y0}–{y1}  "
          f"v=#{vc[0]:02x}{vc[1]:02x}{vc[2]:02x}  "
          f"h=#{hc[0]:02x}{hc[1]:02x}{hc[2]:02x}  "
          f"ΔLab={dist:.1f}  {'✓ CONTAINER' if passed else '✗ mismatch'}")

    if passed:
        # Canonical color = median of vertical and horizontal samples
        canon = tuple(int((vc[c] + hc[c]) / 2) for c in range(3))
        containers.append({
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "w":  x1 - x0 + 1,
            "h":  y1 - y0 + 1,
            "color": canon,
            "hex":   "#%02x%02x%02x" % canon,
        })

print(f"\n  Confirmed containers: {len(containers)}")
for i, c in enumerate(containers):
    print(f"    C{i+1}  x={c['x0']} y={c['y0']}  {c['w']}×{c['h']}px  {c['hex']}")


# ── Step 5: merge adjacent containers with the same color ─────────────────────
# Sometimes a tall container gets split into two bands if a few middle rows
# have slightly shifted gutter color (e.g. due to anti-aliasing at the top
# of the letter zone). Merge any two consecutive containers whose colors are
# Lab-close AND whose Y ranges are within 5px of each other.

def merge_containers(cs, lab_thr=LAB_CLOSE, gap_thr=6):
    merged = []
    for c in cs:
        if merged and \
           c["y0"] - merged[-1]["y1"] <= gap_thr and \
           lab_dist(rgb_to_lab(merged[-1]["color"]), rgb_to_lab(c["color"])) < lab_thr:
            m = merged[-1]
            # Extend
            m["y1"] = c["y1"]; m["h"] = m["y1"] - m["y0"] + 1
            m["x0"] = min(m["x0"], c["x0"]); m["x1"] = max(m["x1"], c["x1"])
            m["w"]  = m["x1"] - m["x0"] + 1
            # Re-average color
            avg = tuple((m["color"][ch] + c["color"][ch]) // 2 for ch in range(3))
            m["color"] = avg; m["hex"] = "#%02x%02x%02x" % avg
        else:
            merged.append(dict(c))
    return merged

containers = merge_containers(containers)

print(f"\n  After merge: {len(containers)} containers")
for i, c in enumerate(containers):
    print(f"    C{i+1}  x={c['x0']} y={c['y0']}  {c['w']}×{c['h']}px  {c['hex']}")


# ── Step 6: flat synthetic template (rectangles only) ────────────────────────

synth_flat = np.zeros((H, W, 3), dtype=np.uint8)
for c in containers:
    synth_flat[c["y0"]:c["y1"]+1, c["x0"]:c["x1"]+1] = c["color"]

synth_flat_img  = Image.fromarray(synth_flat, "RGB")
synth_flat_path = OUT / "synthetic_template_flat.png"
synth_flat_img.save(synth_flat_path)

# ── Step 6b: detect corners + measure radius → re-render with rounded corners ─
# Run the same pipeline we perfected for corner calibration, but on the flat
# synthetic template so we can render the final template with accurate geometry.

# Corner classification from the content image.
# classify_corners in the shared module uses region["component"] (the binary
# connected-component mask), which is perfectly rectangular in the flat template
# and would return all-square. Instead we classify by color proximity:
# sample the corner patch from the content image and check how many pixels
# are close to the container's background color. Missing bg → rounded.

COLOR_TOL = 35   # max-channel distance to container bg → "this pixel is bg"

def _classify_corner_content(arr_content, container, corner):
    """
    Classify a corner as rounded or square by examining pixel colors from
    the content image.

    Uses two concentric patches (same approach as shared classify_corners):
      - Outer patch: ~10% of the shorter container dimension
      - Inner extreme sub-patch: outermost ~30% of that, right at the corner tip
    The inner sub-patch is where rounded vs square shows most clearly.
    A rounded corner has mostly-black pixels in the extreme tip (the cutout).
    A square corner is fully filled with the container background color.
    """
    x0, y0 = container["x0"], container["y0"]
    x1, y1 = container["x1"], container["y1"]
    w, h   = container["w"], container["h"]
    bg     = np.array(container["color"], dtype=int)

    s = max(14, int(min(w, h) * 0.10))   # outer patch size
    q = max(5,  s // 3)                   # inner extreme corner size

    if corner == "tl":
        outer = arr_content[y0:y0+s,   x0:x0+s  ]
        inner = outer[:q, :q]
    elif corner == "tr":
        outer = arr_content[y0:y0+s,   x1-s+1:x1+1]
        inner = outer[:q, -q:]
    elif corner == "bl":
        outer = arr_content[y1-s+1:y1+1, x0:x0+s]
        inner = outer[-q:, :q]
    else:
        outer = arr_content[y1-s+1:y1+1, x1-s+1:x1+1]
        inner = outer[-q:, -q:]

    if inner.size == 0:
        return ("uncertain", 0.5)

    # fill = fraction of inner extreme pixels that match the container bg color
    diff = np.abs(inner.astype(int) - bg).max(axis=2)
    fill = float((diff < COLOR_TOL).mean())

    if fill > 0.80:   return ("square",    round(fill, 2))
    elif fill < 0.40: return ("rounded",   round(1-fill, 2))
    else:             return ("uncertain", round(abs(fill-0.5)*2, 2))

print("\n  Running corner detection on content image...")

# Build region-like dicts from containers for measure_corner_radii
regions_flat = []
for i, c in enumerate(containers):
    corners = {k: _classify_corner_content(arr, c, k)
               for k in ("tl", "tr", "bl", "br")}
    # Extend the bounding box by 2px at the rounded edges so the arc scan
    # catches the faint top/bottom anti-aliased rows that the content-image
    # bounding box misses (those rows are just barely above black in the
    # template but get cut off in the content image region detection).
    tl = corners.get("tl", ("square",))[0] == "rounded"
    tr = corners.get("tr", ("square",))[0] == "rounded"
    bl = corners.get("bl", ("square",))[0] == "rounded"
    br = corners.get("br", ("square",))[0] == "rounded"
    TIP_EXTEND = 2
    y_top  = c["y0"] - TIP_EXTEND if (tl or tr) else c["y0"]
    y_bot  = c["y1"] + TIP_EXTEND if (bl or br) else c["y1"]
    h_ext  = (c["h"] + (TIP_EXTEND if (tl or tr) else 0)
                     + (TIP_EXTEND if (bl or br) else 0))
    regions_flat.append({
        "id":        f"R{i+1}",
        "x": c["x0"], "y": y_top,
        "w": c["w"],  "h": h_ext,
        "median_rgb": c["color"],
        "hex":        c["hex"],
        "corners":    corners,
    })
    rounded = [k for k, v in corners.items() if v[0] == "rounded"]
    print(f"    {regions_flat[-1]['id']}  rounded corners: {rounded if rounded else 'none'}")

# measure_corner_radii scans pixel-level arc geometry on the content image
region_radii, canonical_r = shared.measure_corner_radii(arr, regions_flat)
print(f"  Canonical radius: {canonical_r}px")
for r in regions_flat:
    rounded = [k for k, v in r["corners"].items() if v[0] == "rounded"]
    if rounded:
        print(f"    {r['id']}  rounded: {rounded}")

# Re-render: PIL rounded_rectangle + square-corner overpaint
from PIL import ImageDraw as _ID
synth_img = Image.new("RGB", (W, H), (0, 0, 0))
draw      = _ID.Draw(synth_img)

for r in regions_flat:
    x, y, w, h = r["x"], r["y"], r["w"], r["h"]
    fill    = r["median_rgb"]
    corners = r["corners"]
    tl = corners.get("tl", ("square",))[0] == "rounded"
    tr = corners.get("tr", ("square",))[0] == "rounded"
    bl = corners.get("bl", ("square",))[0] == "rounded"
    br = corners.get("br", ("square",))[0] == "rounded"
    rad = canonical_r if canonical_r > 0 else 0

    if any((tl, tr, bl, br)) and rad > 0:
        draw.rounded_rectangle([x, y, x+w, y+h], radius=rad, fill=fill)
        # Overpaint square corners back
        if not tl: draw.rectangle([x,       y,       x+rad,   y+rad  ], fill=fill)
        if not tr: draw.rectangle([x+w-rad, y,       x+w,     y+rad  ], fill=fill)
        if not bl: draw.rectangle([x,       y+h-rad, x+rad,   y+h    ], fill=fill)
        if not br: draw.rectangle([x+w-rad, y+h-rad, x+w,     y+h    ], fill=fill)
    else:
        draw.rectangle([x, y, x+w, y+h], fill=fill)

synth_path = OUT / "synthetic_template.png"
synth_img.save(synth_path)
print(f"\n  → {synth_path}")

# ── 4K render with supersampling anti-aliasing ─────────────────────────────────
# PIL rounded_rectangle has no built-in AA. Fix: render at 2× (8K) then
# downscale to 4K with Lanczos — the downscale averages the staircase pixels
# into a smooth gradient, equivalent to 4× SSAA.
_4K_W  = 3840
_SS    = 4                          # supersampling factor
_SS_W  = _4K_W * _SS
_scale = _SS_W / W
_SS_H  = round(H * _scale)
_ss_rad = round(canonical_r * _scale)

synth_ss = Image.new("RGB", (_SS_W, _SS_H), (0, 0, 0))
draw_ss  = _ID.Draw(synth_ss)

for r in regions_flat:
    x  = round(r["x"] * _scale)
    y  = round(r["y"] * _scale)
    w  = round(r["w"] * _scale)
    h  = round(r["h"] * _scale)
    fill    = r["median_rgb"]
    corners = r["corners"]
    tl = corners.get("tl", ("square",))[0] == "rounded"
    tr = corners.get("tr", ("square",))[0] == "rounded"
    bl = corners.get("bl", ("square",))[0] == "rounded"
    br = corners.get("br", ("square",))[0] == "rounded"
    rad = _ss_rad

    if any((tl, tr, bl, br)) and rad > 0:
        draw_ss.rounded_rectangle([x, y, x+w, y+h], radius=rad, fill=fill)
        if not tl: draw_ss.rectangle([x,       y,       x+rad,   y+rad  ], fill=fill)
        if not tr: draw_ss.rectangle([x+w-rad, y,       x+w,     y+rad  ], fill=fill)
        if not bl: draw_ss.rectangle([x,       y+h-rad, x+rad,   y+h    ], fill=fill)
        if not br: draw_ss.rectangle([x+w-rad, y+h-rad, x+w,     y+h    ], fill=fill)
    else:
        draw_ss.rectangle([x, y, x+w, y+h], fill=fill)

# Downscale 8K → 4K with Lanczos to produce smooth anti-aliased edges
_4K_H     = round(H * (_4K_W / W))
synth_4k  = synth_ss.resize((_4K_W, _4K_H), Image.LANCZOS)
synth_4k_path = OUT / "synthetic_template_4k.png"
synth_4k.save(synth_4k_path)
print(f"  → {synth_4k_path}  ({_4K_W}×{_4K_H}px  {_SS}× SSAA, rendered at {_SS_W}×{_SS_H})")


# ── Step 7: verify — run detect_regions on synthetic template ─────────────────

print("\n  Verifying detect_regions on synthetic template...")
img_s, arr_s, regions_s = shared.detect_regions(synth_path)
for r in regions_s:
    r["hex"] = "#%02x%02x%02x" % r["median_rgb"]
    print(f"    {r['id']}  {r['w']}×{r['h']}px  {r['hex']}")

original = Path("template.png")
has_orig = original.exists()
if has_orig:
    print("\n  Verifying detect_regions on ORIGINAL template...")
    img_o, arr_o, regions_o = shared.detect_regions(original)
    for r in regions_o:
        r["hex"] = "#%02x%02x%02x" % r["median_rgb"]
        print(f"    {r['id']}  {r['w']}×{r['h']}px  {r['hex']}")


# ── Evidence board ─────────────────────────────────────────────────────────────

print("\n  Generating evidence board...")

BW, BH = 3840, 2160
FONTS = shared.FONTS; INK = shared.INK; INK_S = shared.INK_SOFT
PAPER = shared.PAPER; CYAN = (0,217,255); OXIDE = shared.OXIDE; GREEN = shared.GREEN

im, d = shared.canvas(
    title    = "VectorVision — SYNTHETIC TEMPLATE GENERATOR  /  BIDIRECTIONAL EDGE-STRIP DETECTION",
    subtitle = (
        f"Vertical margin scan (left+right {MARGIN_W}px strips) → Y bands.  "
        f"Horizontal top/bottom scan ({STRIP_H}px strips) → X extents + cross-validation.  "
        f"Confirmed: {len(containers)} containers."
    )
)

BY = 180; BHH = BH - BY - 60
NCOLS = 3 if has_orig else 2
CW    = (BW - 120) // NCOLS

# ── Col 1: content image + detection overlay ──────────────────────────────────
cx1 = 60
shared.panel_box(d, cx1, BY, CW-20, BHH, title="INPUT  ·  VERTICAL + HORIZONTAL SCAN STRIPS")
ox, oy, nw, nh = shared.draw_fitted_image(
    im, img, (cx1+20, BY+56, cx1+CW-40, BY+BHH-20))
sc = nw / W

over = Image.new("RGBA", im.size, (0,0,0,0))
od   = ImageDraw.Draw(over)

# Draw left/right vertical margin strips
lx0 = ox + int(cx_left  * sc);         lx1 = ox + int((cx_left  + MARGIN_W) * sc)
rx0 = ox + int((cx_right - MARGIN_W) * sc); rx1 = ox + int(cx_right * sc)
od.rectangle([lx0, oy, lx1, oy+nh], fill=(0,217,255,40))
od.rectangle([rx0, oy, rx1, oy+nh], fill=(0,217,255,40))
od.rectangle([lx0, oy, lx1, oy+nh], outline=(0,217,255,200), width=2)
od.rectangle([rx0, oy, rx1, oy+nh], outline=(0,217,255,200), width=2)

# Draw detected container boxes + top/bottom strip indicators
box_colors = [(0,217,255),(89,200,80),(255,215,0),(255,100,60)]
for i, c in enumerate(containers):
    bx0 = ox + int(c["x0"] * sc); by0 = oy + int(c["y0"] * sc)
    bx1 = ox + int(c["x1"] * sc); by1 = oy + int(c["y1"] * sc)
    col = box_colors[i % len(box_colors)] + (200,)
    for t in range(3): od.rectangle([bx0-t,by0-t,bx1+t,by1+t], outline=col)
    # top strip
    sh_px = int(STRIP_H * sc)
    od.rectangle([bx0, by0, bx1, by0+sh_px], fill=col[:3]+(50,))
    od.rectangle([bx0, by1-sh_px, bx1, by1], fill=col[:3]+(50,))
    shared.label_box(d, bx0+8, by0+8,
                     f"C{i+1}  {c['w']}×{c['h']}  {c['hex']}",
                     fill=col[:3], outline=col[:3], txtfill="black", font=FONTS["tiny"])

im = Image.alpha_composite(im.convert("RGBA"), over).convert("RGB")
d  = ImageDraw.Draw(im)

# ── Col 2: synthetic template ─────────────────────────────────────────────────
cx2 = cx1 + CW
shared.panel_box(d, cx2, BY, CW-20, BHH, title="OUTPUT  ·  SYNTHETIC TEMPLATE")
ox2, oy2, nw2, nh2 = shared.draw_fitted_image(
    im, synth_img, (cx2+20, BY+56, cx2+CW-40, BY+BHH-20))
sc2 = nw2 / W
d2  = ImageDraw.Draw(im)
for r in regions_s:
    rx = ox2+int(r["x"]*sc2); ry = oy2+int(r["y"]*sc2)
    rw = int(r["w"]*sc2);     rh = int(r["h"]*sc2)
    for t in range(2): d2.rectangle([rx-t,ry-t,rx+rw+t,ry+rh+t], outline=CYAN)
    shared.label_box(d, rx+8, ry+8, f"{r['id']}  {r['w']}×{r['h']}  {r['hex']}",
                     fill=INK, outline=INK, txtfill="white", font=FONTS["tiny"])

# ── Col 3: original template (reference) ──────────────────────────────────────
if has_orig:
    cx3 = cx2 + CW
    shared.panel_box(d, cx3, BY, CW-20, BHH, title="REFERENCE  ·  ORIGINAL TEMPLATE")
    ox3, oy3, nw3, nh3 = shared.draw_fitted_image(
        im, img_o, (cx3+20, BY+56, cx3+CW-40, BY+BHH-20))
    sc3 = nw3 / img_o.width
    for r in regions_o:
        rx = ox3+int(r["x"]*sc3); ry = oy3+int(r["y"]*sc3)
        rw = int(r["w"]*sc3);     rh = int(r["h"]*sc3)
        for t in range(2): d2.rectangle([rx-t,ry-t,rx+rw+t,ry+rh+t], outline=OXIDE)
        shared.label_box(d, rx+8, ry+8, f"{r['id']}  {r['w']}×{r['h']}  {r['hex']}",
                         fill=OXIDE, outline=OXIDE, txtfill="white", font=FONTS["tiny"])

# ── Comparison table ──────────────────────────────────────────────────────────
if has_orig and len(regions_s) == len(regions_o):
    ty = BY + BHH - 220
    shared.panel_box(d, 60, ty, BW-120, 200,
                     title="COMPARISON  ·  SYNTHETIC vs ORIGINAL")
    hdrs = ["ID","SYNTH W","SYNTH H","SYNTH HEX","ORIG W","ORIG H","ORIG HEX","ΔW","ΔH"]
    xs   = [90,250,400,550,760,910,1060,1260,1390]
    ry   = ty+56
    for hx,ht in zip(xs,hdrs): d.text((hx,ry),ht,fill=INK_S,font=FONTS["tiny"])
    ry += 30
    for rs,ro in zip(regions_s,regions_o):
        dw=rs["w"]-ro["w"]; dh=rs["h"]-ro["h"]
        vals=[rs["id"],str(rs["w"]),str(rs["h"]),rs["hex"],
              str(ro["w"]),str(ro["h"]),ro["hex"],f"{dw:+d}",f"{dh:+d}"]
        for vx,vt in zip(xs,vals):
            col = (OXIDE if abs(int(vt.replace('+',''))) > 2 else GREEN) \
                  if vx in xs[-2:] else INK
            d.text((vx,ry),vt,fill=col,font=FONTS["tiny"])
        ry += 28

im.save(OUT / "TEMPLATE_GEN_BOARD.png")
print(f"  → {OUT / 'TEMPLATE_GEN_BOARD.png'}")
print(f"\nDone. {len(containers)} containers confirmed by cross-validation.")
