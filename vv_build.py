#!/usr/bin/env python3
"""
VectorVision — HTML/CSS Reconstruction Output

Runs the full calibrated detection pipeline and emits two files:

  tokens.css          — CSS custom properties only (importable into any project)
  reconstruction.html — Self-contained pixel-accurate layout reconstruction

Usage:
  python vv_build.py <template.png> [content.png] [output_dir]

  template.png  — blank/background image for geometry detection
  content.png   — (optional) full image with content for padding detection
  output_dir    — defaults to out/

The reconstruction uses:
  - Global pooled arc-fit corner radius (not estimated from region height)
  - Group-max dimension snapping (tolerates 1-2px anti-aliasing noise)
  - Per-corner border-radius (mixed-corner regions supported)
  - Absolute pixel dimensions at 1:1 source scale, centered in viewport
  - CSS custom properties for every design token
  - Internal padding per region (requires content image)
"""

import sys
import math
import numpy as np
from pathlib import Path
from PIL import Image
from importlib.util import spec_from_file_location, module_from_spec

# ── Load shared detection module ───────────────────────────────────────────────

_s = spec_from_file_location("shared", Path(__file__).with_name("vv_engine.py"))
shared = module_from_spec(_s)
_s.loader.exec_module(shared)

# ── CLI args ───────────────────────────────────────────────────────────────────

src     = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "template.png"
)
# Optional: content image for padding detection
content_arg = Path(sys.argv[2]) if len(sys.argv) > 2 else None
out_arg     = Path(sys.argv[3]) if len(sys.argv) > 3 else None

# Detect whether argv[2] is a content image or the output dir
if content_arg and content_arg.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
    content_src = content_arg
    out = out_arg or Path("out")
else:
    content_src = None
    out = content_arg or Path("out")

out.mkdir(parents=True, exist_ok=True)

print(f"VectorVision /  HTML Output")
print(f"  Template : {src}")
if content_src:
    print(f"  Content  : {content_src}  (padding detection enabled)")
print(f"  Output   : {out}\n")

# ── Detection pipeline ─────────────────────────────────────────────────────────

print("Running detection...")
img, arr, regions = shared.detect_regions(src)
src_w, src_h = img.size

for r in regions:
    r["corners"] = shared.classify_corners(arr, r)
    r["hex"] = "#%02x%02x%02x" % r["median_rgb"]

tokens = shared.cluster_tokens(regions)
layout = shared.infer_layout(regions, src_w, src_h)
region_radii, canonical_r = shared.measure_corner_radii(arr, regions)
snap = shared.snap_dimensions(regions)

print(f"  {len(regions)} regions detected")
print(f"  Canonical radius: {canonical_r}px")
for line in snap["report"]:
    print(f"  {line}")

# ── Apply snapped dimensions to regions ────────────────────────────────────────

for r in regions:
    r["w_snapped"] = snap["w_snap"].get(r["w"], r["w"])
    r["h_snapped"] = snap["h_snap"].get(r["h"], r["h"])

# ── Padding detection (requires content image) ─────────────────────────────────

DIFF_THR   = 20    # max-channel diff between content and template → counts as content
MIN_FILL   = 0.02  # fraction of row/col that must be content to register

def _detect_padding(arr_template, arr_content, region):
    x, y, w, h = region["x"], region["y"], region["w"], region["h"]
    t_crop = arr_template[y:y+h, x:x+w].astype(int)
    c_crop = arr_content[y:y+h,  x:x+w].astype(int)
    diff   = np.abs(c_crop - t_crop).max(axis=2)
    mask   = diff > DIFF_THR
    row_fill = mask.mean(axis=1)
    col_fill = mask.mean(axis=0)
    cr = np.where(row_fill >= MIN_FILL)[0]
    cc = np.where(col_fill >= MIN_FILL)[0]
    if not len(cr) or not len(cc):
        return {"top": 0, "right": 0, "bottom": 0, "left": 0}
    return {
        "top":    int(cr[0]),
        "bottom": h - 1 - int(cr[-1]),
        "left":   int(cc[0]),
        "right":  w - 1 - int(cc[-1]),
    }

def _snap_padding(per_region, tol=4):
    """Group-max snap across all regions per side."""
    def group_max(values, tol):
        groups = []
        for v in sorted(values):
            for g in groups:
                if abs(v - max(g)) <= tol:
                    g.append(v); break
            else:
                groups.append([v])
        return {v: max(g) for g in groups for v in g}

    canonical = {}
    snapped   = {rid: {} for rid in per_region}
    for side in ("top", "right", "bottom", "left"):
        vals     = [per_region[rid][side] for rid in per_region]
        snap_map = group_max(vals, tol)
        biggest  = max(set(vals), key=vals.count)
        canonical[side] = snap_map[biggest]
        for rid in per_region:
            snapped[rid][side] = snap_map[per_region[rid][side]]
    return canonical, snapped

if content_src:
    arr_content = np.array(Image.open(content_src).convert("RGB"))
    raw_padding = {}
    for r in regions:
        raw_padding[r["id"]] = _detect_padding(arr, arr_content, r)
        p = raw_padding[r["id"]]
        print(f"  {r['id']} padding  T={p['top']} R={p['right']} B={p['bottom']} L={p['left']}")
    canonical_pad, snapped_pad = _snap_padding(raw_padding)
    print(f"  Canonical padding: T={canonical_pad['top']} R={canonical_pad['right']} "
          f"B={canonical_pad['bottom']} L={canonical_pad['left']}")
    for r in regions:
        r["padding"] = snapped_pad[r["id"]]
else:
    canonical_pad = {"top": 0, "right": 0, "bottom": 0, "left": 0}
    for r in regions:
        r["padding"] = {"top": 0, "right": 0, "bottom": 0, "left": 0}

# ── Derive token name → hex mapping ───────────────────────────────────────────
# tokens list: [{"name": str, "hex": str, "regions": [rid, ...]}]
# Build region-id → token lookup

rid_to_token = {}
for t in tokens:
    for rid in t["regions"]:
        rid_to_token[rid] = t

# ── CSS corner-radius value for a region ──────────────────────────────────────

def css_border_radius(region: dict, r_px: int) -> str:
    """
    Returns a border-radius CSS value string for this region.
    Uses per-corner classification. Only emits the property when at least
    one corner is rounded.
    """
    c = region.get("corners", {})
    def v(k):
        return f"{r_px}px" if c.get(k, ("square",))[0] == "rounded" else "0"
    tl, tr, br, bl = v("tl"), v("tr"), v("br"), v("bl")
    if all(x == "0" for x in (tl, tr, br, bl)):
        return ""
    # Shorthand: TL TR BR BL
    return f"{tl} {tr} {br} {bl}"


# ── Build CSS custom properties ────────────────────────────────────────────────

# Named design tokens from source detection (includes bg token)
token_vars = []
for t in tokens:
    token_vars.append((f"--color-{t['name']}", t["hex"]))

# Layout tokens — derived from snapped canonical values
margin_h = layout.get("margin_left", 0)   # left and right margin are symmetric
margin_v = layout.get("margin_top", 0)
gaps     = layout.get("gaps", [])
gap_unit = layout.get("gap_unit", 4)

# Use the most common gap value as the canonical gap
canonical_gap = max(set(gaps), key=gaps.count) if gaps else gap_unit

token_vars.append(("--margin-h",        f"{margin_h}px"))
token_vars.append(("--margin-v",        f"{margin_v}px"))
token_vars.append(("--gap",             f"{canonical_gap}px"))
token_vars.append(("--radius",          f"{canonical_r}px"))
if content_src:
    token_vars.append(("--padding-top",     f"{canonical_pad['top']}px"))
    token_vars.append(("--padding-right",   f"{canonical_pad['right']}px"))
    token_vars.append(("--padding-bottom",  f"{canonical_pad['bottom']}px"))
    token_vars.append(("--padding-left",    f"{canonical_pad['left']}px"))
token_vars.append(("--source-width",    f"{src_w}px"))
token_vars.append(("--source-height",   f"{src_h}px"))


# ── tokens.css ────────────────────────────────────────────────────────────────

tokens_css_lines = [
    "/* ─────────────────────────────────────────────────────────",
    f" * VectorVision design tokens — extracted from {src.name}",
    f" * Source size: {src_w}×{src_h}px",
    f" * Canonical corner radius: {canonical_r}px",
    f" * ─────────────────────────────────────────────────────────",
    " */",
    "",
    ":root {",
]
for name, val in token_vars:
    tokens_css_lines.append(f"  {name}: {val};")
tokens_css_lines += ["}", ""]

tokens_css = "\n".join(tokens_css_lines)
(out / "tokens.css").write_text(tokens_css, encoding="utf-8")
print(f"\n  → {out / 'tokens.css'}")


# ── reconstruction.html ────────────────────────────────────────────────────────

# Region-level CSS — one class per region
region_css_blocks = []
region_html_blocks = []

for r in regions:
    rid   = r["id"].lower()         # r01, r02, …
    tok   = rid_to_token.get(r["id"])
    color = tok["hex"] if tok else r["hex"]
    color_var = f"var(--color-{tok['name']})" if tok else color

    w_px  = r["w_snapped"]
    h_px  = r["h_snapped"]
    br    = css_border_radius(r, canonical_r)

    pad  = r.get("padding", {"top": 0, "right": 0, "bottom": 0, "left": 0})
    has_pad = any(v > 0 for v in pad.values())

    css = f".region-{rid} {{\n"
    css += f"  background: {color_var};\n"
    css += f"  width: {w_px}px;\n"
    css += f"  height: {h_px}px;\n"
    if has_pad:
        css += f"  padding: {pad['top']}px {pad['right']}px {pad['bottom']}px {pad['left']}px;\n"
    if br:
        css += f"  border-radius: {br};\n"
    css += "}"

    region_css_blocks.append(css)

    # Semantic data attrs so an engineer can easily identify what's what
    attrs = (
        f'class="region region-{rid}"'
        f' data-id="{r["id"]}"'
        f' data-token="{tok["name"] if tok else "unknown"}"'
        f' data-color="{color}"'
    )
    region_html_blocks.append(f"    <div {attrs}></div>")

region_css_str  = "\n\n".join(region_css_blocks)
region_html_str = "\n".join(region_html_blocks)

# Derive layout container width from snapped widths
container_w = max(r["w_snapped"] for r in regions)
container_h = (
    sum(r["h_snapped"] for r in regions)
    + canonical_gap * (len(regions) - 1)
    + margin_v * 2
)

# Format token var list for the embedded :root block
root_vars_str = "\n".join(f"  {n}: {v};" for n, v in token_vars)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>VectorVision — {src.stem}</title>

  <!--
    Generated by VectorVision
    Template: {src.name}  ({src_w}×{src_h}px)
    Content:  {content_src.name if content_src else "none"}
    Canonical corner radius: {canonical_r}px
    Canonical padding: T={canonical_pad['top']} R={canonical_pad['right']} B={canonical_pad['bottom']} L={canonical_pad['left']}px
    Regions: {len(regions)}
    Tokens: {", ".join(t["name"] for t in tokens)}
  -->

  <style>
    /* ── Design tokens ─────────────────────────────────────── */
    :root {{
{root_vars_str}
    }}

    /* ── Reset ─────────────────────────────────────────────── */
    *, *::before, *::after {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }}

    /* ── Page shell ─────────────────────────────────────────── */
    html, body {{
      min-height: 100vh;
      background: var(--color-bg, #050505);
      display: flex;
      align-items: center;
      justify-content: center;
    }}

    /* ── Layout container ──────────────────────────────────── */
    .layout {{
      display: flex;
      flex-direction: column;
      gap: var(--gap);
      padding: var(--margin-v) var(--margin-h);
      width: {container_w + margin_h * 2}px;
    }}

    /* ── Base region ────────────────────────────────────────── */
    .region {{
      flex-shrink: 0;
    }}

    /* ── Per-region overrides ───────────────────────────────── */
{region_css_str}
  </style>
</head>
<body>

  <div class="layout">
{region_html_str}
  </div>

</body>
</html>
"""

html_path = out / "reconstruction.html"
html_path.write_text(html, encoding="utf-8")
print(f"  → {html_path}")

# ── Summary ────────────────────────────────────────────────────────────────────

print(f"\nDone.")
print(f"  tokens.css       — {len(token_vars)} custom properties")
print(f"  reconstruction   — {len(regions)} regions, R={canonical_r}px, {container_w}×{container_h}px container")
print(f"  Gap: {canonical_gap}px  Margins: H={margin_h}px V={margin_v}px")
