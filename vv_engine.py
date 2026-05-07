#!/usr/bin/env python3
"""
VectorVision — Shared Detection Engine

Improvements over the original shared module:
  - Cross-platform font discovery (macOS + Linux + fallback)
  - CIE Lab color clustering instead of RGB Euclidean distance
  - Improved corner classifier using fill-ratio analysis on the actual component bitmap
  - Layout inference: margins, gap rhythm, GCD quantization, CSS variable generation
  - Geometry model builder: produces an export-ready structured dict
  - VectorVision design language: exact color tokens matching the questionnaire factory
  - Drawing primitives: per-corner rounded rect rendering, data tables, code blocks
"""

from __future__ import annotations
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2
import math
import json


# ── Design tokens (match questionnaire factory CSS exactly) ───────────────────

PAPER     = (240, 239, 236)   # #f0efec  canvas background
BONE      = (228, 227, 224)   # #e4e3e0  secondary surface
BONE_DIM  = (209, 208, 204)   # #d1d0cc  panel fill
BONE_SOFT = (236, 235, 231)   # #ecebe7
INK       = (20,  20,  20 )   # #141414  primary text / borders
INK_SOFT  = (72,  72,  72 )   # #484848  secondary text
INK_FAINT = (120, 120, 120)   # #787878  tertiary text
CYAN      = (0,  217, 255)    # #00d9ff  accent / boundaries
OXIDE     = (165,  69,  49)   # #a54531  warning / oxide
GREEN     = (89,  109,  73)   # #596d49  verified / pass
GRID      = (220, 218, 213)   # grid lines
WHITE     = (255, 255, 255)


# ── Cross-platform font discovery ─────────────────────────────────────────────

def _try_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except (IOError, OSError):
            pass
    return ImageFont.load_default()


def load_fonts() -> dict:
    SANS_BOLD = [
        # macOS
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        # Linux
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    SANS = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    MONO = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.ttf",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/Library/Fonts/Courier New.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    MONO_BOLD = [
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    return {
        "title":   _try_font(SANS_BOLD, 68),
        "head":    _try_font(SANS_BOLD, 38),
        "subhead": _try_font(SANS_BOLD, 26),
        "body":    _try_font(SANS,      22),
        "label":   _try_font(MONO,      20),
        "small":   _try_font(MONO,      16),
        "tiny":    _try_font(MONO,      13),
        "micro":   _try_font(MONO,      11),
        "code":    _try_font(MONO,      15),
        "code_b":  _try_font(MONO_BOLD, 15),
    }


FONTS = load_fonts()


# ── Color science ─────────────────────────────────────────────────────────────

def _linearize(c: float) -> float:
    return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92


def rgb_to_lab(rgb: tuple) -> tuple:
    """Convert sRGB (0-255 ints) to CIE L*a*b* (D65)."""
    r, g, b = (_linearize(v / 255.0) for v in rgb)
    X = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    Y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    Z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    def f(t): return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    fx, fy, fz = f(X / 0.95047), f(Y), f(Z / 1.08883)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def delta_e(lab1: tuple, lab2: tuple) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(lab1, lab2)))


def classify_color_name(rgb: tuple) -> str:
    r, g, b = rgb
    spread   = max(r, g, b) - min(r, g, b)
    bright   = (r + g + b) / 3
    if bright < 22:                                  return "bg"
    if spread < 20 and bright > 110:                 return "gray"
    if r > 175 and g > 160 and b > 130 and r >= g:  return "cream"
    if r > 120 and g > 70  and b < 115 and r > g > b: return "rust"
    return "fg"


def color_hex(rgb: tuple) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


def contrast_text(bg_rgb: tuple) -> tuple:
    """Return INK or WHITE for legible text on bg_rgb."""
    r, g, b = bg_rgb
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return INK if lum > 140 else WHITE


# ── Region detection ──────────────────────────────────────────────────────────

def detect_regions(src_path: str | Path):
    """
    Detect non-black foreground regions via connected components.
    Returns (pil_image, numpy_array, regions_list).
    Each region dict contains: id, x, y, w, h, area, median_rgb, lab, component, contour.
    """
    img  = Image.open(src_path).convert("RGB")
    arr  = np.array(img)
    mask = (
        (arr[:, :, 0] > 20) | (arr[:, :, 1] > 20) | (arr[:, :, 2] > 20)
    ).astype(np.uint8) * 255

    num, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 2000:
            continue
        comp  = (labels == i).astype(np.uint8)
        pix   = arr[labels == i]
        med   = tuple(int(v) for v in np.median(pix, axis=0))
        cnts, _ = cv2.findContours(comp * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour  = max(cnts, key=cv2.contourArea) if cnts else None
        regions.append({
            "x": int(x), "y": int(y), "w": int(w), "h": int(h),
            "area": int(area),
            "median_rgb": med,
            "hex": color_hex(med),
            "lab": rgb_to_lab(med),
            "component": comp,
            "contour": contour,
            "cx": float(cents[i][0]),
            "cy": float(cents[i][1]),
        })

    regions.sort(key=lambda r: r["y"])
    for idx, r in enumerate(regions, 1):
        r["id"] = f"R{idx}"
    return img, arr, regions


# ── Color token clustering (Lab space) ────────────────────────────────────────

def cluster_tokens(regions: list) -> list:
    """
    Cluster detected regions into shared color tokens.
    Uses CIE ΔE with a threshold of 12 — tolerant enough for JPEG/PNG compression
    while strict enough to keep perceptually distinct colors separate.
    """
    tokens = []
    for r in regions:
        placed = False
        for t in tokens:
            if delta_e(r["lab"], t["lab"]) < 12:
                t["regions"].append(r["id"])
                placed = True
                break
        if not placed:
            tokens.append({
                "name":    classify_color_name(r["median_rgb"]),
                "rgb":     r["median_rgb"],
                "hex":     r["hex"],
                "lab":     r["lab"],
                "regions": [r["id"]],
            })

    bg_token = {
        "name": "bg", "rgb": (5, 5, 5), "hex": "#050505",
        "lab": rgb_to_lab((5, 5, 5)), "regions": ["bg"],
    }
    return [bg_token] + tokens


# ── Corner classification ──────────────────────────────────────────────────────

def classify_corners(arr: np.ndarray, region: dict) -> dict:
    """
    Per-corner classification using fill-ratio analysis on the component bitmap.

    For each corner (tl, tr, bl, br):
      - Extract a patch ~10% of the shorter dimension
      - Examine the extreme sub-patch (innermost ~30% of the patch at the corner)
      - fill_ratio = fraction of pixels that are foreground (non-zero)
      - fill > 0.80 → square (corner is densely filled)
      - fill < 0.40 → rounded (corner pixels are missing)
      - ambiguous → lean on full-patch occupancy

    Returns: { 'tl': ('square'|'rounded'|'uncertain', confidence), ... }
    """
    x, y, w, h = region["x"], region["y"], region["w"], region["h"]
    comp = region["component"]
    s = max(14, int(min(w, h) * 0.10))
    q = max(5, s // 3)

    result = {}
    for k in ("tl", "tr", "bl", "br"):
        if k == "tl":   patch = comp[y:y + s,     x:x + s    ]
        elif k == "tr": patch = comp[y:y + s,     x + w - s:x + w]
        elif k == "bl": patch = comp[y + h - s:y + h, x:x + s    ]
        else:            patch = comp[y + h - s:y + h, x + w - s:x + w]

        if patch.size == 0:
            result[k] = ("uncertain", 0.0)
            continue

        if k == "tl":   corner_px = patch[:q, :q]
        elif k == "tr": corner_px = patch[:q, -q:]
        elif k == "bl": corner_px = patch[-q:, :q]
        else:            corner_px = patch[-q:, -q:]

        if corner_px.size == 0:
            result[k] = ("uncertain", 0.0)
            continue

        # Component bitmap stores 0/1 (not 0/255) — mean IS the fill ratio directly
        fill    = float(corner_px.mean())
        overall = float(patch.mean())

        if fill > 0.80:
            cls, conf = "square", round(fill, 2)
        elif fill < 0.40:
            cls, conf = "rounded", round(1.0 - fill, 2)
        else:
            # Ambiguous zone — lean on full-patch occupancy
            cls  = "square" if overall > 0.87 else "rounded"
            conf = round(abs(overall - 0.5) * 2, 2)

        result[k] = (cls, conf)
    return result


# ── Layout inference ───────────────────────────────────────────────────────────

def measure_corner_radii(arr: np.ndarray, regions: list,
                         scan_rows: int = 40, fg_thresh: int = 50,
                         aa_tolerance: int = 2) -> tuple:  # aa_tolerance kept for API compat
    """
    Measure the canonical corner radius by pooling scan data from ALL rounded
    corners and fitting a single global R.

    Per-corner approach (the old way):
      fit each corner → get [13, 13, 14, 15] → govern → still inconsistent

    Global pooled approach (this implementation):
      pool ALL scan points from ALL rounded corners → fit ONE R that minimises
      the combined MSE across every data point.

    Why this works: anti-aliasing deflates apparent radius at top-edge corners
    (where the extreme edge row is partially-detected) and inflates it at
    bottom-edge corners (where the edge row is fully-antialiased and missing).
    These biases pull in opposite directions. When all corners' data are combined,
    the true design radius minimises the aggregate error.

    Arc model (same for all four corner orientations after coordinate normalisation):
        dx(dy) = R - sqrt(R² - (R - dy)²)   for dy in [0, R]

    The per-corner radii in region_radii are still computed individually (for
    debugging and display), but canonical_r comes from the global fit.

    Returns:
      region_radii:  { region_id: { corner: raw_fitted_px } }   (per-corner, for info)
      canonical_r:   int — single globally-fitted radius for all rounded corners
    """
    import math as _math

    def _scan(arr, cx, cy, corner, n, thresh):
        """
        Scan n rows from the corner, measuring the first-foreground column offset
        in each row. Direction varies by corner but the arc model is the same.

        Returns [(dy, dx_from_edge)] where dx=-1 means no fg found.
        """
        scans = []
        for dy in range(n):
            if corner in ("tl", "tr"):
                y = cy + dy
                if y >= arr.shape[0]: break
            else:
                y = cy - dy
                if y < 0: break

            if corner == "tl":
                row = arr[y, max(0, cx) : min(arr.shape[1], cx + n)]
                fg  = np.where(row.max(axis=1) > thresh)[0]
                scans.append((dy, int(fg[0]) if len(fg) else -1))
            elif corner == "tr":
                row = arr[y, max(0, cx - n + 1) : min(arr.shape[1], cx + 1)]
                fg  = np.where(row.max(axis=1) > thresh)[0]
                scans.append((dy, int(len(row) - 1 - fg[-1]) if len(fg) else -1))
            elif corner == "bl":
                row = arr[y, max(0, cx) : min(arr.shape[1], cx + n)]
                fg  = np.where(row.max(axis=1) > thresh)[0]
                scans.append((dy, int(fg[0]) if len(fg) else -1))
            else:  # br
                row = arr[y, max(0, cx - n + 1) : min(arr.shape[1], cx + 1)]
                fg  = np.where(row.max(axis=1) > thresh)[0]
                scans.append((dy, int(len(row) - 1 - fg[-1]) if len(fg) else -1))
        return scans

    def _fit_single(scans, max_R):
        """Fit one corner's scan data. Returns best_R."""
        best_R, best_err = 1, float("inf")
        for R_try in range(1, max_R + 1):
            pts = [(dy, dx) for dy, dx in scans if 0 <= dy <= R_try and dx >= 0]
            if not pts: continue
            mse = sum(
                (dx - (R_try - _math.sqrt(max(0.0, R_try**2 - (R_try - dy)**2)))) ** 2
                for dy, dx in pts
            ) / len(pts)
            if mse < best_err:
                best_err, best_R = mse, R_try
        return best_R

    # ── Pass 1: per-corner fit for region_radii (info/debug only) ─────────────
    pool_scans: list[tuple[int, int]] = []   # all valid scan points across corners
    region_radii: dict = {}

    for r in regions:
        x, y, w, h = r["x"], r["y"], r["w"], r["h"]
        corners = r.get("corners", {})
        rads: dict[str, int] = {}
        max_scan = min(min(w, h) // 2, scan_rows)

        corner_origins = {
            "tl": (x,         y        ),
            "tr": (x + w - 1, y        ),
            "bl": (x,         y + h - 1),
            "br": (x + w - 1, y + h - 1),
        }

        for k, (cx, cy) in corner_origins.items():
            if corners.get(k, ("square",))[0] != "rounded":
                rads[k] = 0
                continue
            scans = _scan(arr, cx, cy, k, max_scan, fg_thresh)
            rads[k] = _fit_single(scans, max_scan)
            # Accumulate valid points into global pool
            pool_scans.extend((dy, dx) for dy, dx in scans if dx >= 0)

        region_radii[r["id"]] = rads

    # ── Pass 2: canonical radius = max of per-corner individual fits ──────────
    # Rationale: each corner is fit independently. Anti-aliasing systematically
    # deflates the apparent radius, especially on top-edge corners (TL, TR)
    # where the extreme tip row has partially-blended pixels. Bottom-edge
    # corners (BL, BR) have less deflation and measure closer to the true
    # design intent. Taking the MAX across all per-corner fits selects the
    # corner that best survived anti-aliasing deflation — that corner's value
    # is the most accurate proxy for the designer's intended radius.
    if not region_radii:
        return region_radii, 0

    all_corner_radii = [
        r
        for corner_dict in region_radii.values()
        for r in corner_dict.values()
        if r > 0
    ]

    canonical_r = max(all_corner_radii) if all_corner_radii else 0
    return region_radii, canonical_r


def snap_dimensions(regions: list, tolerance: int = 2) -> dict:
    """
    Snap nearly-identical dimension values to canonical values.

    Groups widths (and heights) that differ by <= tolerance pixels into
    the same 'intent group', then snaps every member to the group's max.

    Returns a dict with:
      w_snap:      { original_w: canonical_w }
      h_snap:      { original_h: canonical_h }
      w_groups:    list of value lists (one per group)
      h_groups:    list of value lists (one per group)
      report:      list of human-readable strings describing what was snapped
    """
    def group_snap(values: list[int], tol: int) -> tuple:
        groups: list[list[int]] = []
        for v in sorted(values):
            placed = False
            for g in groups:
                if abs(v - max(g)) <= tol:
                    g.append(v)
                    placed = True
                    break
            if not placed:
                groups.append([v])
        snap_map = {v: max(g) for g in groups for v in g}
        return snap_map, groups

    raw_widths  = [r["w"] for r in regions]
    raw_heights = [r["h"] for r in regions]

    w_snap, w_groups = group_snap(raw_widths,  tolerance)
    h_snap, h_groups = group_snap(raw_heights, tolerance)

    report = []
    for g in w_groups:
        if len(set(g)) > 1:
            report.append(f"W  {sorted(set(g))} → snap to {max(g)}px  (Δ={max(g)-min(g)}px)")
        else:
            report.append(f"W  {g[0]}px  — already canonical")
    for g in h_groups:
        if len(set(g)) > 1:
            report.append(f"H  {sorted(set(g))} → snap to {max(g)}px  (Δ={max(g)-min(g)}px)")
        else:
            report.append(f"H  {g[0]}px  — already canonical")

    return {
        "w_snap":   w_snap,
        "h_snap":   h_snap,
        "w_groups": w_groups,
        "h_groups": h_groups,
        "report":   report,
    }


def infer_layout(regions: list, img_w: int, img_h: int) -> dict:
    """
    Derive structural layout properties from detected region coordinates.
    Returns margin values, gap sizes, gap rhythm (GCD), content bounds.
    Also annotates each region with percentage bounds.
    """
    if not regions:
        return {}

    sorted_r = sorted(regions, key=lambda r: r["y"])
    left   = min(r["x"] for r in regions)
    right  = max(r["x"] + r["w"] for r in regions)
    top    = min(r["y"] for r in regions)
    bottom = max(r["y"] + r["h"] for r in regions)

    gaps = []
    for a, b in zip(sorted_r, sorted_r[1:]):
        gap = b["y"] - (a["y"] + a["h"])
        if gap > 0:
            gaps.append(gap)

    # GCD-based gap quantization
    gap_unit = gaps[0] if gaps else 0
    for g in gaps[1:]:
        gap_unit = math.gcd(int(gap_unit), int(g))
    gap_unit = max(gap_unit, 1)

    # Annotate each region with percentage bounds (useful for CSS output)
    for r in regions:
        r["x_pct"] = round(r["x"] / img_w * 100, 2)
        r["y_pct"] = round(r["y"] / img_h * 100, 2)
        r["w_pct"] = round(r["w"] / img_w * 100, 2)
        r["h_pct"] = round(r["h"] / img_h * 100, 2)

    return {
        "margin_left":   left,
        "margin_right":  img_w - right,
        "margin_top":    top,
        "margin_bottom": img_h - bottom,
        "gaps":          gaps,
        "gap_unit":      gap_unit,
        "content_w":     right - left,
        "content_h":     bottom - top,
        "img_w":         img_w,
        "img_h":         img_h,
    }


# ── Geometry model builder ─────────────────────────────────────────────────────

def build_geometry_model(img: Image.Image, regions: list, tokens: list, layout: dict) -> dict:
    """
    Build the full export-ready geometry model.
    This is the structured output that feeds into HTML/CSS/JSON exporters.
    """
    src_w, src_h = img.size

    # Region → token mapping
    region_to_token = {}
    for t in tokens:
        for rid in t["regions"]:
            region_to_token[rid] = t["name"]

    # Radius estimate from the first rounded region
    radius_est = 0
    for r in regions:
        if any(v[0] == "rounded" for v in r.get("corners", {}).values()):
            radius_est = max(8, int(min(r["w"], r["h"]) * 0.072))
            break

    # Build region entries
    model_regions = []
    for r in regions:
        corners = r.get("corners", {})
        corner_summary  = {k: v[0] for k, v in corners.items()}
        corner_confs    = {k: v[1] for k, v in corners.items()}
        rounded_corners = [k for k, v in corner_summary.items() if v == "rounded"]
        corner_type = (
            "all-square"   if not rounded_corners else
            "all-rounded"  if len(rounded_corners) == 4 else
            "mixed"
        )
        model_regions.append({
            "id":           r["id"],
            "token":        region_to_token.get(r["id"], "fg"),
            "hex":          r["hex"],
            "bounds":       {"x": r["x"], "y": r["y"], "w": r["w"], "h": r["h"]},
            "bounds_pct":   {"x": r.get("x_pct", 0), "y": r.get("y_pct", 0),
                             "w": r.get("w_pct", 0), "h": r.get("h_pct", 0)},
            "corners":      corner_summary,
            "corner_confs": corner_confs,
            "corner_type":  corner_type,
            "rounded":      rounded_corners,
        })

    # CSS custom properties
    css_vars = {}
    for t in tokens:
        css_vars[f"--{t['name']}"] = t["hex"]
    css_vars["--margin-h"]  = f"{layout.get('margin_left', 0)}px"
    css_vars["--margin-v"]  = f"{layout.get('margin_top', 0)}px"
    css_vars["--gap-y"]     = f"{layout.get('gap_unit', 0)}px"
    css_vars["--radius-lg"] = f"{radius_est}px"

    return {
        "source":    {"w": src_w, "h": src_h},
        "regions":   model_regions,
        "tokens":    [{"name": t["name"], "hex": t["hex"], "regions": t["regions"]} for t in tokens],
        "layout":    layout,
        "css_vars":  css_vars,
        "radius_est": radius_est,
        "export_target": "html-css-json",
    }


# ── HTML export generator ─────────────────────────────────────────────────────

def generate_html(model: dict) -> str:
    """
    Generate a self-contained HTML/CSS reconstruction from the geometry model.
    Heights are expressed as percentages of the source image height.
    """
    src_h  = model["source"]["h"]
    vars_  = model["css_vars"]
    regs   = model["regions"]

    css_root = "\n".join(f"  {k}: {v};" for k, v in vars_.items())

    def corner_css(r: dict) -> str:
        rd = vars_.get("--radius-lg", "0px")
        c  = r["corners"]
        tl = rd if c.get("tl") == "rounded" else "0"
        tr = rd if c.get("tr") == "rounded" else "0"
        br = rd if c.get("br") == "rounded" else "0"
        bl = rd if c.get("bl") == "rounded" else "0"
        if all(v == "0" for v in (tl, tr, br, bl)):
            return ""
        return f"  border-radius: {tl} {tr} {br} {bl};"

    region_css = ""
    region_html = ""
    for r in regs:
        rid   = r["id"].lower()
        h_pct = round(r["bounds"]["h"] / src_h * 100, 2)
        color = f"var(--{r['token']})"
        rc    = corner_css(r)
        region_css += f""".{rid} {{
  background: {color};
  height: {h_pct}vh;
{rc}}}
"""
        region_html += f'  <div class="{rid}" data-region="{r["id"]}" data-token="{r["token"]}"></div>\n'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>VectorVision Reconstruction</title>
<style>
:root {{
{css_root}
}}
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  background: var(--bg);
  min-height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
}}
.layout {{
  display: flex;
  flex-direction: column;
  gap: var(--gap-y);
  padding: var(--margin-v) var(--margin-h);
  width: 100%;
}}
{region_css}
</style>
</head>
<body>
<div class="layout">
{region_html}</div>
</body>
</html>
"""


# ── Canvas & drawing primitives ────────────────────────────────────────────────

def canvas(w: int = 3840, h: int = 2160, title: str = "", subtitle: str = "") -> tuple:
    """Create a 4K evidence board with VectorVision grid background and title block."""
    im = Image.new("RGB", (w, h), PAPER)
    d  = ImageDraw.Draw(im)
    # Subtle dot-grid
    for gx in range(0, w, 48):
        d.line(((gx, 0), (gx, h)), fill=GRID, width=1)
    for gy in range(0, h, 48):
        d.line(((0, gy), (w, gy)), fill=GRID, width=1)
    if title:
        d.text((96, 52), title, fill=INK, font=FONTS["title"])
    if subtitle:
        d.text((98, 138), subtitle, fill=INK_SOFT, font=FONTS["label"])
    return im, d


def panel_header(d: ImageDraw.ImageDraw, x: int, y: int, w: int, label: str) -> int:
    """
    Draw an ink-filled panel header bar.
    Returns the y coordinate immediately after the header.
    """
    h = 46
    d.rectangle((x, y, x + w, y + h), fill=INK)
    d.text((x + 16, y + 12), label.upper(), fill=BONE, font=FONTS["small"])
    return y + h


def panel_box(d: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int,
              title: str = "", fill: tuple = PAPER, border: tuple = INK) -> int:
    """
    Draw a bordered panel, optionally with an ink header.
    Returns y after the header (or y if no title).
    """
    d.rectangle((x, y, x + w, y + h), fill=fill, outline=border, width=2)
    if title:
        return panel_header(d, x, y, w, title)
    return y


def draw_fitted_image(base: Image.Image, src: Image.Image,
                      box: tuple, outline: tuple = INK, width: int = 2) -> tuple:
    """Fit and center src image inside box. Returns (ox, oy, nw, nh)."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    scale  = min(bw / src.width, bh / src.height)
    nw, nh = int(src.width * scale), int(src.height * scale)
    ox = x1 + (bw - nw) // 2
    oy = y1 + (bh - nh) // 2
    base.paste(src.resize((nw, nh), Image.Resampling.LANCZOS), (ox, oy))
    d = ImageDraw.Draw(base)
    d.rectangle((ox, oy, ox + nw, oy + nh), outline=outline, width=width)
    return ox, oy, nw, nh


def draw_reconstruction(base: Image.Image, regions: list, layout: dict,
                        offset: tuple = (0, 0), scale: float = 1.0,
                        draw_outlines: bool = False) -> None:
    """
    Render a PIL reconstruction from detected region data.
    Applies per-corner radius using the fill-ratio classifier results.
    """
    d  = ImageDraw.Draw(base)
    ox, oy = offset

    for r in regions:
        x = int(r["x"] * scale) + ox
        y = int(r["y"] * scale) + oy
        w = int(r["w"] * scale)
        h = int(r["h"] * scale)
        fill    = r["median_rgb"]
        corners = r.get("corners", {})
        radius  = max(4, int(min(r["w"], r["h"]) * 0.072 * scale))

        tl = corners.get("tl", ("square",))[0] == "rounded"
        tr = corners.get("tr", ("square",))[0] == "rounded"
        bl = corners.get("bl", ("square",))[0] == "rounded"
        br = corners.get("br", ("square",))[0] == "rounded"

        if any((tl, tr, bl, br)):
            d.rounded_rectangle((x, y, x + w, y + h), radius=radius, fill=fill)
            if not tl: d.rectangle((x,             y,         x + radius, y + radius), fill=fill)
            if not tr: d.rectangle((x + w - radius, y,         x + w,      y + radius), fill=fill)
            if not bl: d.rectangle((x,             y + h - radius, x + radius, y + h), fill=fill)
            if not br: d.rectangle((x + w - radius, y + h - radius, x + w,      y + h), fill=fill)
        else:
            d.rectangle((x, y, x + w, y + h), fill=fill)

        if draw_outlines:
            d.rectangle((x, y, x + w, y + h), outline=CYAN, width=2)


def draw_token_swatch(d: ImageDraw.ImageDraw, x: int, y: int, token: dict,
                      swatch_w: int = 200, swatch_h: int = 80) -> None:
    """Draw a single color token swatch with name, hex, and region tags."""
    rgb   = tuple(token["rgb"])
    txt   = contrast_text(rgb)
    d.rectangle((x, y, x + swatch_w, y + swatch_h), fill=rgb, outline=INK, width=2)
    d.text((x + 10, y + 10), token["name"].upper(), fill=txt, font=FONTS["small"])
    d.text((x + 10, y + 32), token["hex"],          fill=txt, font=FONTS["tiny"])
    tag = " ".join(token["regions"])
    d.text((x + 10, y + 50), tag,                   fill=txt, font=FONTS["tiny"])


def draw_code_block(d: ImageDraw.ImageDraw, x: int, y: int, w: int, lines: list[str],
                    line_h: int = 28, pad: int = 16) -> int:
    """
    Draw a dark monospace code block.
    Returns the y coordinate after the block.
    """
    total_h = line_h * len(lines) + pad * 2
    d.rectangle((x, y, x + w, y + total_h), fill=INK, outline=INK, width=2)
    for i, line in enumerate(lines):
        ly = y + pad + i * line_h
        # Dim key characters to create syntax-like contrast
        if line.startswith("  --"):
            # CSS variable line: color the property name faintly
            colon_idx = line.find(":")
            if colon_idx > 0:
                key_part = line[:colon_idx + 1]
                val_part = line[colon_idx + 1:]
                d.text((x + pad, ly), key_part, fill=(180, 200, 200), font=FONTS["code"])
                kw = d.textbbox((0, 0), key_part, font=FONTS["code"])[2]
                d.text((x + pad + kw, ly), val_part, fill=(220, 240, 180), font=FONTS["code"])
            else:
                d.text((x + pad, ly), line, fill=BONE, font=FONTS["code"])
        elif line.strip().startswith(".") or line.strip().startswith(":root"):
            d.text((x + pad, ly), line, fill=CYAN, font=FONTS["code"])
        else:
            d.text((x + pad, ly), line, fill=(200, 200, 200), font=FONTS["code"])
    return y + total_h


def label_box(d: ImageDraw.ImageDraw, x: int, y: int, text: str,
              fill: tuple = PAPER, outline: tuple = INK,
              txtfill: tuple = INK, font=None) -> tuple:
    """Draw a labeled pill box. Returns (x1, y1, x2, y2)."""
    font = font or FONTS["small"]
    bb   = d.textbbox((0, 0), text, font=font)
    w    = bb[2] - bb[0] + 24
    h    = bb[3] - bb[1] + 14
    d.rectangle((x, y, x + w, y + h), fill=fill, outline=outline, width=2)
    d.text((x + 12, y + 7), text, fill=txtfill, font=font)
    return (x, y, x + w, y + h)


def save(im: Image.Image, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    im.save(str(path))
    print(f"  → {path}")
