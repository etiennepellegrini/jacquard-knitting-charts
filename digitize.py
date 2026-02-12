#!/usr/bin/env python3
"""Digitize jacquard knitting charts from a PDF into CSV matrices.

Each cell is classified as:
  0 — outside silhouette (white/background)
  1 — dark gray/black
  2 — orange/terra cotta
"""

import argparse
from pathlib import Path

import cv2
import fitz
import numpy as np
from scipy.signal import find_peaks

PDF_PATH = Path("pull-femme-nilla.pdf")

PAGES = [
    (0, "DOS", "dos.csv"),
    (1, "DEMI-DEVANT DROIT", "devant_droit.csv"),
    (2, "DEMI-DEVANT GAUCHE", "devant_gauche.csv"),
    (3, "MANCHES", "manches.csv"),
]

DPI = 300
DARK_PIXEL_THRESHOLD = 128
MORPH_KERNEL_SIZE = 50
PEAK_DISTANCE = 5


# ---------------------------------------------------------------------------
# Step 1 — PDF to image
# ---------------------------------------------------------------------------

def render_page(doc: fitz.Document, page_idx: int) -> np.ndarray:
    """Render a PDF page to an RGB numpy array at DPI resolution."""
    page = doc.load_page(page_idx)
    scale = DPI / 72
    mat = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=mat)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 4:  # RGBA → RGB
        img = img[:, :, :3]
    return img


# ---------------------------------------------------------------------------
# Step 2 — Chart bounding box
# ---------------------------------------------------------------------------

def find_chart_bbox(img: np.ndarray) -> tuple[int, int, int, int]:
    """Find bounding box of the chart grid area.

    Returns (x0, y0, x1, y1) in pixel coordinates.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    # Mask: non-white pixels (colored or dark)
    mask = ((hsv[:, :, 1] > 20) | (hsv[:, :, 2] < 200)).astype(np.uint8) * 255
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No chart area found")
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    return x, y, x + w, y + h


# ---------------------------------------------------------------------------
# Step 3 — Grid line detection
# ---------------------------------------------------------------------------

def _projection(gray_crop: np.ndarray, axis: int, row_slice: slice = slice(None)) -> np.ndarray:
    """Compute normalized projection of dark pixels along an axis.

    axis=0 → vertical projection (sum down rows → one value per column)
    axis=1 → horizontal projection (sum across cols → one value per row)
    """
    dark = (gray_crop[row_slice, :] < DARK_PIXEL_THRESHOLD).astype(np.float64)
    proj = dark.sum(axis=axis)
    if proj.max() > 0:
        proj /= proj.max()
    return proj


def _find_and_regularize(proj: np.ndarray, height_thresh: float) -> np.ndarray:
    """Find peaks in a projection and regularize them to a uniform grid."""
    peaks, properties = find_peaks(proj, height=height_thresh, distance=PEAK_DISTANCE)
    if len(peaks) < 3:
        return peaks

    # Compute spacings and median
    spacings = np.diff(peaks)
    med = np.median(spacings)

    # Keep only peaks consistent with regular spacing
    # Walk through peaks and accept those that are ~med apart
    regular = [peaks[0]]
    for p in peaks[1:]:
        gap = p - regular[-1]
        # Accept if gap is close to a multiple of med
        ratio = gap / med
        nearest_mult = round(ratio)
        if nearest_mult >= 1 and abs(ratio - nearest_mult) < 0.35:
            # Interpolate missing lines if there's a gap > 1.5*med
            if nearest_mult > 1:
                for k in range(1, nearest_mult):
                    interp = int(round(regular[-1] + k * (gap / nearest_mult)))
                    regular.append(interp)
            regular.append(p)

    return np.array(regular)


def detect_grid_lines(crop: np.ndarray, is_sleeve: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Detect horizontal and vertical grid lines in the cropped chart image.

    Returns (h_lines, v_lines) — arrays of pixel positions within the crop.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)

    # Horizontal lines: project along axis=0 gives one value per row
    h_proj = _projection(gray, axis=1)
    h_lines = _find_and_regularize(h_proj, height_thresh=0.3)

    # Vertical lines
    if is_sleeve:
        # Find the widest band of rows (by horizontal extent of colored content)
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        colored_mask = ((hsv[:, :, 1] > 40) | (hsv[:, :, 2] < 180)).astype(np.uint8)
        row_widths = np.zeros(gray.shape[0])
        for r in range(gray.shape[0]):
            cols = np.where(colored_mask[r] > 0)[0]
            if len(cols) > 0:
                row_widths[r] = cols[-1] - cols[0]

        # Use the widest 30% of rows for vertical projection
        threshold = np.percentile(row_widths[row_widths > 0], 70) if np.any(row_widths > 0) else 0
        wide_rows = np.where(row_widths >= threshold)[0]
        if len(wide_rows) > 0:
            row_slice = slice(wide_rows[0], wide_rows[-1] + 1)
        else:
            row_slice = slice(None)

        v_proj = _projection(gray, axis=0, row_slice=row_slice)
        v_lines = _find_and_regularize(v_proj, height_thresh=0.15)
    else:
        v_proj = _projection(gray, axis=0)
        v_lines = _find_and_regularize(v_proj, height_thresh=0.3)

    return h_lines, v_lines


# ---------------------------------------------------------------------------
# Step 4 — Cell classification
# ---------------------------------------------------------------------------

def classify_cells(crop: np.ndarray, h_lines: np.ndarray, v_lines: np.ndarray) -> np.ndarray:
    """Classify each cell in the grid.

    Returns an integer matrix of shape (n_rows, n_cols) with values 0, 1, or 2.
    """
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    n_rows = len(h_lines) - 1
    n_cols = len(v_lines) - 1
    matrix = np.zeros((n_rows, n_cols), dtype=np.int32)

    for r in range(n_rows):
        y0 = h_lines[r]
        y1 = h_lines[r + 1]
        cy = (y0 + y1) // 2
        # Sample patch: ~1/3 of cell height centered
        patch_h = max(3, (y1 - y0) // 3)
        py0 = max(0, cy - patch_h // 2)
        py1 = min(hsv.shape[0], cy + patch_h // 2 + 1)

        for c in range(n_cols):
            x0 = v_lines[c]
            x1 = v_lines[c + 1]
            cx = (x0 + x1) // 2
            patch_w = max(3, (x1 - x0) // 3)
            px0 = max(0, cx - patch_w // 2)
            px1 = min(hsv.shape[1], cx + patch_w // 2 + 1)

            patch = hsv[py0:py1, px0:px1]
            if patch.size == 0:
                matrix[r, c] = 0
                continue

            h_med = np.median(patch[:, :, 0])
            s_med = np.median(patch[:, :, 1])
            v_med = np.median(patch[:, :, 2])

            matrix[r, c] = _classify_pixel(h_med, s_med, v_med)

    return matrix


def _classify_pixel(h: float, s: float, v: float) -> int:
    """Classify a single HSV sample.

    OpenCV HSV: H 0-180, S 0-255, V 0-255.
    """
    # Orange/terra cotta
    if s > 128 and v > 102:
        if (2 <= h <= 13) or h <= 2 or h >= 175:
            return 2
        # Broader orange range for slightly different shades
        if h <= 25 and s > 100:
            return 2

    # Dark gray/black
    if s < 64 and v < 140:
        return 1

    # White / background / outside silhouette
    return 0


# ---------------------------------------------------------------------------
# Step 5 — CSV export
# ---------------------------------------------------------------------------

def export_csv(matrix: np.ndarray, path: str | Path) -> None:
    """Write matrix as CSV, flipped so row 0 = bottom of chart (cast-on edge)."""
    flipped = matrix[::-1, :]
    np.savetxt(path, flipped, fmt="%d", delimiter=",")


# ---------------------------------------------------------------------------
# Step 6 — Summary
# ---------------------------------------------------------------------------

def print_summary(name: str, matrix: np.ndarray) -> None:
    """Print dimensions and value breakdown."""
    total = matrix.size
    rows, cols = matrix.shape
    print(f"\n{'=' * 50}")
    print(f"  {name}: {rows} rows × {cols} cols")
    print(f"{'=' * 50}")
    for val, label in [(0, "outside/white"), (1, "dark gray"), (2, "orange")]:
        count = int((matrix == val).sum())
        pct = 100 * count / total if total > 0 else 0
        print(f"  {val} ({label:14s}): {count:6d}  ({pct:5.1f}%)")
    print()


# ---------------------------------------------------------------------------
# Debug helpers
# ---------------------------------------------------------------------------

def _save_debug_page(debug_dir: Path, name: str, img: np.ndarray, bbox: tuple,
                     crop: np.ndarray, h_lines: np.ndarray, v_lines: np.ndarray,
                     matrix: np.ndarray) -> None:
    """Save debug images for a single chart page."""
    from PIL import Image, ImageDraw

    debug_dir.mkdir(exist_ok=True)
    prefix = debug_dir / name.lower().replace(" ", "_").replace("-", "_")

    # 1. Full rendered page
    Image.fromarray(img).save(f"{prefix}_page.png")

    # 2. Bounding box overlay
    overlay = img.copy()
    x0, y0, x1, y1 = bbox
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 0, 0), 3)
    Image.fromarray(overlay).save(f"{prefix}_bbox.png")

    # 3. Grid overlay on crop
    grid_img = crop.copy()
    for y in h_lines:
        cv2.line(grid_img, (0, int(y)), (grid_img.shape[1], int(y)), (0, 255, 0), 1)
    for x in v_lines:
        cv2.line(grid_img, (int(x), 0), (int(x), grid_img.shape[0]), (0, 255, 0), 1)
    Image.fromarray(grid_img).save(f"{prefix}_grid.png")

    # 4. Classified color map
    colormap = np.full((matrix.shape[0], matrix.shape[1], 3), 255, dtype=np.uint8)
    colormap[matrix == 1] = [80, 80, 80]      # gray
    colormap[matrix == 2] = [220, 120, 50]     # orange
    # Scale up for visibility
    scale = 4
    big = np.repeat(np.repeat(colormap, scale, axis=0), scale, axis=1)
    Image.fromarray(big).save(f"{prefix}_classified.png")

    # 5. Projection plots (save as simple text visualization via matplotlib if available)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        h_proj = _projection(gray, axis=1)
        v_proj = _projection(gray, axis=0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        ax1.plot(h_proj)
        ax1.set_title("Horizontal projection (one value per row)")
        for y in h_lines:
            ax1.axvline(y, color="r", alpha=0.3, linewidth=0.5)
        ax2.plot(v_proj)
        ax2.set_title("Vertical projection (one value per column)")
        for x in v_lines:
            ax2.axvline(x, color="r", alpha=0.3, linewidth=0.5)
        fig.tight_layout()
        fig.savefig(f"{prefix}_projections.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Digitize jacquard knitting charts from PDF")
    parser.add_argument("--debug", action="store_true", help="Save debug images to debug/")
    parser.add_argument("--pdf", type=Path, default=PDF_PATH, help="Path to input PDF")
    args = parser.parse_args()

    debug_dir = Path("debug") if args.debug else None
    doc = fitz.open(str(args.pdf))

    for page_idx, name, csv_name in PAGES:
        print(f"\nProcessing page {page_idx}: {name}")

        # Step 1 — Render
        img = render_page(doc, page_idx)
        print(f"  Rendered: {img.shape[1]}×{img.shape[0]} px")

        # Step 2 — Bounding box
        bbox = find_chart_bbox(img)
        x0, y0, x1, y1 = bbox
        print(f"  Bounding box: ({x0}, {y0}) → ({x1}, {y1})")
        crop = img[y0:y1, x0:x1]

        # Step 3 — Grid lines
        is_sleeve = (name == "MANCHES")
        h_lines, v_lines = detect_grid_lines(crop, is_sleeve=is_sleeve)
        print(f"  Grid: {len(h_lines)} h-lines × {len(v_lines)} v-lines")
        print(f"  → {len(h_lines)-1} rows × {len(v_lines)-1} cols")

        if len(h_lines) < 2 or len(v_lines) < 2:
            print(f"  WARNING: Insufficient grid lines detected for {name}, skipping")
            continue

        # Refine bbox: snap to outermost grid lines
        refined_x0 = int(v_lines[0])
        refined_x1 = int(v_lines[-1])
        refined_y0 = int(h_lines[0])
        refined_y1 = int(h_lines[-1])
        refined_crop = crop[refined_y0:refined_y1, refined_x0:refined_x1]

        # Adjust grid line positions relative to refined crop
        h_lines_adj = h_lines - refined_y0
        v_lines_adj = v_lines - refined_x0

        # Step 4 — Classify cells
        matrix = classify_cells(refined_crop, h_lines_adj, v_lines_adj)

        # Step 5 — Export CSV
        export_csv(matrix, csv_name)
        print(f"  Saved: {csv_name}")

        # Step 6 — Summary
        print_summary(name, matrix)

        # Debug output
        if debug_dir:
            _save_debug_page(debug_dir, name, img, bbox, crop, h_lines, v_lines, matrix)
            print(f"  Debug images saved to {debug_dir}/")

    doc.close()
    print("Done!")


if __name__ == "__main__":
    main()
