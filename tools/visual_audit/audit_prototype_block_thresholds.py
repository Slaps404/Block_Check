"""Compare simple block thresholds on prototype captures.

This tool is diagnostic only. It has no ground-truth masks, does not measure
segmentation accuracy, and must not be used to choose production thresholds by
itself.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from block.roi_mask import find_cassette_window  # noqa: E402
from verify.scale import block_pixel_scale_for  # noqa: E402

ANALYSIS_MAX_EDGE = 1024
CONTACT_TILE_WIDTH = 240
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
METHODS = (
    "gray_dark_otsu",
    "hsv_value_dark_otsu",
    "hsv_saturation_high_otsu",
    "chroma_high_otsu",
)
CSV_COLUMNS = (
    "filename",
    "diagnostic_only",
    "ground_truth_accuracy",
    "analysis_width",
    "analysis_height",
    "roi_source",
    "method",
    "threshold",
    "foreground_pixels",
    "foreground_coverage",
)


def resize_bounded(image: np.ndarray, max_edge: int) -> np.ndarray:
    """Return a deterministic, aspect-preserving image no larger than max_edge."""
    if max_edge < 1:
        raise ValueError("max_edge must be positive")
    height, width = image.shape[:2]
    scale = min(1.0, max_edge / max(height, width))
    if scale == 1.0:
        return image.copy()
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def analysis_roi(image: np.ndarray) -> tuple[np.ndarray, str]:
    """Crop with the existing cassette-window helper, or use the whole image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    window = find_cassette_window(
        gray,
        pixel_scale=block_pixel_scale_for(image.shape[1]),
    )
    if window is None:
        return image, "full_frame_no_cassette_window"
    x, y, width, height = window
    if width < 1 or height < 1:
        return image, "full_frame_invalid_cassette_window"
    return image[y:y + height, x:x + width], "cassette_window"


def threshold_analysis(
    image: np.ndarray,
) -> dict[str, tuple[float, np.ndarray]]:
    """Return four diagnostic Otsu thresholds and their binary masks."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    chroma = (
        image.max(axis=2).astype(np.int16)
        - image.min(axis=2).astype(np.int16)
    ).astype(np.uint8)
    channels = {
        "gray_dark_otsu": (gray, cv2.THRESH_BINARY_INV),
        "hsv_value_dark_otsu": (hsv[:, :, 2], cv2.THRESH_BINARY_INV),
        "hsv_saturation_high_otsu": (hsv[:, :, 1], cv2.THRESH_BINARY),
        "chroma_high_otsu": (chroma, cv2.THRESH_BINARY),
    }
    results: dict[str, tuple[float, np.ndarray]] = {}
    for name in METHODS:
        channel, direction = channels[name]
        threshold, mask = cv2.threshold(
            channel,
            0,
            255,
            direction + cv2.THRESH_OTSU,
        )
        results[name] = float(threshold), mask
    return results


def analyze_image(
    filename: str,
    image: np.ndarray,
    *,
    max_edge: int = ANALYSIS_MAX_EDGE,
) -> tuple[list[dict[str, str]], np.ndarray, dict[str, np.ndarray]]:
    """Analyze one image without claiming that any mask is correct."""
    bounded = resize_bounded(image, max_edge)
    roi, roi_source = analysis_roi(bounded)
    thresholds = threshold_analysis(roi)
    rows = []
    masks = {}
    for method in METHODS:
        threshold, mask = thresholds[method]
        foreground = int(np.count_nonzero(mask))
        masks[method] = mask
        rows.append({
            "filename": filename,
            "diagnostic_only": "true",
            "ground_truth_accuracy": "not_measured",
            "analysis_width": str(roi.shape[1]),
            "analysis_height": str(roi.shape[0]),
            "roi_source": roi_source,
            "method": method,
            "threshold": f"{threshold:.6f}",
            "foreground_pixels": str(foreground),
            "foreground_coverage": f"{foreground / mask.size:.8f}",
        })
    return rows, roi, masks


def overlay_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Tint diagnostic foreground green."""
    output = image.copy()
    tint = np.zeros_like(output)
    tint[:, :, 1] = 255
    selected = mask > 0
    output[selected] = cv2.addWeighted(
        output[selected], 0.45, tint[selected], 0.55, 0
    )
    return output


def _labeled_tile(image: np.ndarray, label: str) -> np.ndarray:
    height, width = image.shape[:2]
    tile_height = max(1, round(height * CONTACT_TILE_WIDTH / width))
    tile = cv2.resize(
        image,
        (CONTACT_TILE_WIDTH, tile_height),
        interpolation=cv2.INTER_AREA,
    )
    header = np.full((34, CONTACT_TILE_WIDTH, 3), 245, dtype=np.uint8)
    cv2.putText(
        header,
        label[:34],
        (5, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (25, 25, 25),
        1,
        cv2.LINE_AA,
    )
    return np.vstack((header, tile))


def write_contact_sheet(
    panels: list[tuple[str, np.ndarray, dict[str, np.ndarray]]],
    destination: Path,
) -> None:
    """Write one original-plus-four-method row per readable image."""
    banner_text = "DIAGNOSTIC ONLY - NO GROUND-TRUTH ACCURACY"
    if not panels:
        empty = np.full((100, 760, 3), 245, dtype=np.uint8)
        cv2.putText(
            empty,
            f"{banner_text} - NO READABLE IMAGES",
            (15, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 180),
            2,
            cv2.LINE_AA,
        )
        if not cv2.imwrite(str(destination), empty):
            raise OSError(f"could not write contact sheet: {destination}")
        return

    rows = []
    for filename, roi, masks in panels:
        tiles = [_labeled_tile(roi, f"{filename}: original")]
        for method in METHODS:
            tiles.append(_labeled_tile(overlay_mask(roi, masks[method]), method))
        rows.append(np.hstack(tiles))
    banner = np.full((44, rows[0].shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(
        banner,
        banner_text,
        (10, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (0, 0, 180),
        2,
        cv2.LINE_AA,
    )
    contact_sheet = np.vstack([banner, *rows])
    if not cv2.imwrite(str(destination), contact_sheet):
        raise OSError(f"could not write contact sheet: {destination}")


def run_audit(
    input_dir: Path,
    output_dir: Path,
    *,
    max_edge: int = ANALYSIS_MAX_EDGE,
) -> list[dict[str, str]]:
    """Analyze a folder and write diagnostic-only CSV and overlay outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    rows: list[dict[str, str]] = []
    panels = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image_rows, roi, masks = analyze_image(
            path.name,
            image,
            max_edge=max_edge,
        )
        rows.extend(image_rows)
        panels.append((path.name, roi, masks))

    csv_path = output_dir / "threshold_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    write_contact_sheet(panels, output_dir / "threshold_contact_sheet.jpg")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--analysis-max-edge", type=int, default=ANALYSIS_MAX_EDGE)
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"input directory does not exist: {args.input_dir}")
    rows = run_audit(
        args.input_dir,
        args.output_dir,
        max_edge=args.analysis_max_edge,
    )
    print(
        f"Diagnostic only: wrote {len(rows)} method rows; "
        "ground-truth accuracy was not measured."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
