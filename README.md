# Knitting Chart Digitizer

Extracts jacquard knitting charts from `pull-femme-nilla.pdf` (a leopard-print pullover pattern) and outputs them as CSV matrices.

## Charts

| Chart | Description | Rows | Cols |
|---|---|---|---|
| `dos` | Back | 183 | 161 |
| `devant_droit` | Right front | 183 | 82 |
| `devant_gauche` | Left front | 183 | 82 |
| `manches` | Sleeve | 142 | 105 |

Each cell is classified as:
- **0** — outside silhouette (white/background)
- **1** — dark gray/black
- **2** — orange/terra cotta

Row 0 in the CSV = cast-on edge (bottom of chart).

## Setup

```bash
uv sync
```

## Usage

```bash
uv run python digitize.py           # outputs to output/
uv run python digitize.py --debug   # also saves debug images to debug/
```

## Output files (`output/`)

| File | Description |
|---|---|
| `*.csv` | Full cell matrix (0/1/2), one value per stitch |
| `*_counts.csv` | Run-length encoded: alternating black/orange counts per row, `NA` for interior gaps (e.g. neckline) |
| `*_page.png` | Original PDF page rendering at 300 DPI |
| `*_reprod.png` | Reproduction from digitized data at original cell aspect ratio, with grid overlay |

### Counts format

Each row starts counting from dark gray (1), alternating with orange (2). If the row starts with orange, the first count is 0. Interior holes (e.g. the neckline on `dos`) are encoded as `NA`, after which counting restarts from dark gray.

Example: a row `0 0 1 2 2 2 1 1 1 1 1 0 0 2 2 1 1 2 2 2` becomes `1,3,5,NA,0,2,2,3`.

## Debug files (`debug/`, with `--debug`)

| File | Description |
|---|---|
| `*_bbox.png` | Bounding box overlay on full page |
| `*_grid.png` | Detected grid lines overlaid on chart crop |
| `*_classified.png` | Color classification at uniform scale |
| `*_counts_reprod.png` | Round-trip verification: reproduction from counts data |
| `*_projections.png` | Horizontal/vertical dark-pixel projections with detected peaks |

## Sanity checks (run automatically)

- **No interior holes**: no 0-cell inside the non-zero region of a row (neckline on `dos` exempted)
- **Vertical symmetry** (`dos`, `manches`): leading and trailing zeros differ by at most 1 per row
- **Counts round-trip** (debug mode): matrix reconstructed from counts matches original exactly

## How it works

1. **PDF to image** — render each page at 300 DPI via PyMuPDF
2. **Bounding box** — HSV mask of non-white pixels + morphological closing + largest contour
3. **Grid detection** — dark-pixel projection along each axis, peak detection (`scipy.signal.find_peaks`), regularization to uniform spacing, extrapolation at edges
4. **Cell classification** — median HSV of a patch around each cell center, thresholded into 0/1/2
5. **Export** — CSV (flipped so row 0 = cast-on edge) + run-length counts + reproduction images
