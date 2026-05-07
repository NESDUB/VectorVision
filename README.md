# VectorVision

A computer-vision pipeline that reverse-engineers the structural layout of any design image — extracting containers, blobs, and text zones — and reconstructs it as pixel-accurate HTML/CSS.

VectorVision works by comparing a **content image** (the design with real content) against a **template image** (the blank background). Everything that differs between the two is a detected element. The pipeline then groups, aligns, and emits those elements as HTML divs with snapped, canonical positions.

---

## How it works

```
Content image  ──┐
                 ├──► vv_template  ──► Template image
                 │         │
                 └─────────┴──► vv_detect  ──► Blobs + text zones
                                    │
                               vv_group   ──► Row groups
                                    │
                               vv_snap    ──► Canonical column grid
                                    │
                          ┌─────────┴──────────┐
                       vv_layout           vv_build
                    (probe HTML)      (production HTML + CSS)
                                           │
                                       vv_isolate
                                   (per-element cutouts)
```

Each stage is a standalone script you can run and inspect independently. The outputs of each step are visual evidence boards — 4K PNG canvases — so you can verify exactly what was detected before moving on.

---

## Requirements

```
pip install pillow numpy opencv-python pytesseract
```

Tesseract must be installed separately for OCR:
- macOS: `brew install tesseract`
- Ubuntu: `apt install tesseract-ocr`

---

## Scripts

### `vv_engine.py` — Shared Detection Engine

The foundation every other script imports. Not run directly.

Contains all shared logic: container region detection, corner classification, CIE Lab color clustering, corner radius measurement, layout inference (margins, gaps, GCD quantization), CSS token generation, and the 4K canvas drawing primitives used by all evidence boards.

Key improvements over naive approaches:
- CIE Lab color distance instead of RGB Euclidean — perceptually accurate color grouping
- Arc-fit corner radius measurement on actual pixel geometry — not estimated from container height
- Cross-platform font discovery with graceful fallback
- Per-corner border-radius classification (a container can have mixed rounded/square corners)

---

### `vv_template.py` — Synthetic Template Generator

**This is step zero. Every other script depends on its output.**

Takes a single content image and derives a clean blank background template from it — no hand-crafted template required. Uses bidirectional edge-strip cross-projection:

1. Scans the **left and right margin strips** of the image (the inner padding zone where content never reaches) to build a per-row vertical color profile
2. Clusters consecutive rows by CIE Lab proximity into candidate Y bands (the container rows)
3. For each Y band, scans its **top and bottom strip rows** (the vertical padding zone above and below content) to confirm the X extent and background color
4. **Cross-validates**: a container is only confirmed when the color from the vertical scan matches the color from the horizontal scan within a Lab threshold — noise and false positives are dropped
5. Re-renders the confirmed containers with accurate rounded corners using 4× SSAA (renders at 4× resolution, downscales with Lanczos — eliminates staircase artifacts on curved edges)

**Outputs:**
- `synthetic_template.png` — the clean background template at source resolution
- `synthetic_template_4k.png` — 4× supersampled anti-aliased version (the canonical reference)
- `synthetic_template_flat.png` — rectangular version without rounded corners (intermediate)
- `TEMPLATE_GEN_BOARD.png` — 4K evidence board showing every detection step side by side

```bash
python vv_template.py content.png [output_dir]
```

---

### `vv_detect.py` — Blob + Text Detection

The core detection probe. Diffs the content image against the template, then runs connected-component analysis on the diff mask to find every discrete visual element inside each container.

**Two detection passes run simultaneously:**
- **Blob pass** (`DIFF_THR=10`): tight threshold captures anti-aliased edges precisely — eliminates the 2–3px gap that appears between ink edges and bounding boxes at looser thresholds
- **Text pass** (`TEXT_DIFF_THR=20`): wider threshold for Tesseract crops — keeps the content bounding box stable so OCR preprocessing and split-points stay at their calibrated values

**Barcode / thin-sliver merging:** a horizontal morphological close (`MORPH_CLOSE_W=6`) merges barcode segments separated by gaps ≤ 5px without merging distinct letterforms (which have ~8–12px inter-letter gaps). The sweet spot was determined empirically.

**Dark-background OCR split:** for dark containers where a dominant foreground element suppresses weaker text on one side, runs Tesseract twice — once on the full width, once on the right half — and deduplicates by proximity. Recovers text that a single full-width pass misses.

Each detected element is shown as a zoomed tile on a 4K canvas with its bounding box, median color swatch, area, and OCR text (for text zones). The canvas height is computed dynamically — it sizes itself to fit however many elements are detected.

**Outputs:**
- `out_vv_detect/BLOB_PROBE.png` — 4K evidence canvas, all elements per container
- `out_vv_detect/blob_detections.txt` — full detection report

```bash
python vv_detect.py template.png content.png [output_dir]
```

---

### `vv_group.py` — Stage 1: Within-Container Row Grouping

Takes the detected elements from `vv_detect` and groups them into horizontal rows within each container. Two elements belong to the same row if their Y ranges overlap or come within `ROW_Y_TOL=10px` of each other.

Uses **union-find** (disjoint set union) on Y-range proximity — correctly handles rows where elements have slightly different heights or vertical offsets due to detection noise, without requiring any manual threshold tuning per row.

Text zones from Tesseract are included in the grouping alongside blobs — they are assigned to whichever row their Y range overlaps with.

This produces one group per (container, horizontal row), for example:
- `R1.ROW01` — icon badge + rule lines (header strip)
- `R1.ROW02` — the five main letterforms
- `R3.ROW02` — a graphic element + caption text (caption row)

**Outputs:**
- `out_vv_group/TYPE_PROBE.png` — 4K canvas with each element coloured by its row group
- `out_vv_group/type_groups.txt` — full grouping report

```bash
python vv_group.py template.png content.png [output_dir]
```

---

### `vv_snap.py` — Stage 2: Positional Alignment Snapping

Takes the row groups and applies four sequential snapping passes to eliminate sub-pixel detection noise and establish a canonical column grid.

**Four passes:**

| Pass | Scope | Snap direction | Effect |
|------|-------|----------------|--------|
| 1 — H snap | Within each row group | Heights → max | Unifies element heights on the same row |
| 2 — Y snap | Within each row group | Y tops → min | Aligns top edges on the same row |
| 3 — X snap | Globally across all elements | X lefts → min | Aligns columns across all containers |
| 4 — W snap | Per snapped-X column | Widths → max | Unifies widths within the same column |

Pass 3 (global X snap) is the key step — it collapses elements from different containers into shared columns. For example, the M letterform in R1, R2, and R3 all snap to `x=45` and are confirmed as the same column. Text zones on the same left edge also collapse into that column.

**Outputs:**
- `out_vv_snap/SNAP_PROBE.png` — side-by-side canvas: raw detections (gray) vs snapped positions (coloured), with column guide lines and per-element delta arrows
- `out_vv_snap/snap_report.txt` — column grid table + per-element Δx/Δy/Δw/Δh deltas

```bash
python vv_snap.py template.png content.png [output_dir]
```

---

### `vv_layout.py` — Stage 3: HTML Layout Probe

Runs the complete pipeline end-to-end (detection → grouping → snapping) and emits a browser-viewable HTML file with the full nested structure: container divs with absolutely-positioned sub-element divs.

Each element is positioned relative to its container using snapped coordinates. Blob elements show their detected median color as background. Text zones show the actual OCR text. Row group membership is indicated by colored outlines and a legend. Container background colors and border-radius values come from the detection engine.

This script is the verification step before committing to the final production build — open the HTML in a browser and confirm that every element lands in the right place.

**Outputs:**
- `out_vv_layout/reconstruction.html` — open in browser
- `out_vv_layout/snap_report.txt` — column grid + snap deltas

```bash
python vv_layout.py template.png content.png [output_dir]
```

---

### `vv_isolate.py` — Element Isolation

Cuts every detected element out of the content image and places it on a backdrop that matches its container's background color — showing each element exactly as it appears in context, isolated.

The backdrop is automatically sized to the **nearest standard aspect ratio** based on the element's natural proportions:

`1:1` · `16:9` · `9:16` · `4:3` · `3:4` · `3:2` · `2:3` · `5:4` · `4:5` · `21:9` · `4:1` · `1:4` · `8:1` · `1:8`

For example, a wide barcode strip at 458×59px has a natural ratio of ~7.76 → snaps to `8:1` → backdrop sized to 984×123px. A square icon snaps to `1:1`. A tall letterform snaps to `2:3` or `3:4`.

An optional filter argument lets you isolate a single element by ID for quick inspection.

**Outputs:**
- `out_vv_isolate/elements/` — one PNG per element, named by element ID
- `out_vv_isolate/ISOLATE_SHEET.png` — contact sheet grid of all elements (when running on all)

```bash
python vv_isolate.py template.png content.png [output_dir]          # all elements
python vv_isolate.py - - - R4.B02                                   # single element
```

---

### `vv_build.py` — Production HTML + CSS Output

The final output stage. Runs the full container-level detection pipeline and emits two production-ready files:

- `tokens.css` — CSS custom properties for every design token: colors, margins, gaps, corner radius, padding, source dimensions. Importable into any project.
- `reconstruction.html` — self-contained, pixel-accurate HTML reconstruction of the full layout. Uses the detected corner radius, per-corner border-radius classification, group-max dimension snapping, and detected internal padding (when a content image is provided).

This is the integration target for the element-level pipeline from `vv_layout`. Currently reconstructs at the container level; sub-element nesting from the blob pipeline is the next integration step.

```bash
python vv_build.py template.png [content.png] [output_dir]
```

---

### `pipeline.yaml` — Pipeline Configuration

Central configuration file for all pass thresholds. Every tunable parameter is documented inline — diff thresholds, zone size minimums, area thresholds, OCR confidence cutoffs, color family filter distances, and the 4K board render settings. Each pass can be independently enabled or disabled.

---

## Pipeline execution order

```bash
# 1. Generate the blank template from your content image
python vv_template.py  my_design.png

# 2. Verify blob + text detection (visual sign-off)
python vv_detect.py    out/synthetic_template.png  my_design.png

# 3. Verify row grouping
python vv_group.py     out/synthetic_template.png  my_design.png

# 4. Verify positional snapping + column grid
python vv_snap.py      out/synthetic_template.png  my_design.png

# 5. Verify HTML layout in browser
python vv_layout.py    out/synthetic_template.png  my_design.png

# 6. Isolate individual elements (optional)
python vv_isolate.py   out/synthetic_template.png  my_design.png

# 7. Emit production HTML + CSS tokens
python vv_build.py     out/synthetic_template.png  my_design.png
```

Each script writes its output to a local `out_vv_*/` directory alongside the script. All output directories and generated images are excluded from version control via `.gitignore`.
