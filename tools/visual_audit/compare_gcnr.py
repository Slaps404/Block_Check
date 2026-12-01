"""Compare lighting with manually annotated tissue/wax ROIs, not segmentation.

Usage: python tools/visual_audit/compare_gcnr.py --regions regions.json --output DIR
JSON: {"images": [{"path": "...", "label": "15 deg", "reference_size":
[1200, 899], "tissue": [polygon, ...], "background": [polygon, ...]}]}.
Polygons contain [x, y] coordinates in the declared reference image dimensions.
Relative image paths are resolved against the JSON file's directory.
gCNR = 1 - sum(min(normalized tissue histogram, normalized wax histogram)).
Reference: https://pmc.ncbi.nlm.nih.gov/articles/PMC8354776/
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def gcnr(tissue: np.ndarray, background: np.ndarray, bins: int = 64) -> float:
    """Histogram overlap on a fixed 8-bit domain, independently normalized."""
    if not isinstance(bins, int) or not 2 <= bins <= 256:
        raise ValueError('bins must be an integer from 2 to 256')
    histograms = []
    for samples in (tissue, background):
        values = np.asarray(samples).ravel()
        if (not values.size or not np.isfinite(values).all()
                or values.min() < 0 or values.max() > 255):
            raise ValueError('samples must be nonempty, finite, and in [0, 255]')
        hist = np.histogram(values, bins=bins, range=(0, 256))[0]
        histograms.append(hist / hist.sum())
    return float(1 - np.minimum(*histograms).sum())


def region_masks(shape: tuple[int, int], regions: dict) -> tuple:
    """Rasterize human-selected regions at native resolution, without thresholds."""
    height, width = shape
    reference = np.asarray(regions['reference_size'], dtype=float)
    if reference.shape != (2,) or not np.isfinite(reference).all() or (reference <= 0).any():
        raise ValueError('reference_size must contain positive width and height')
    masks = []
    for kind in ('tissue', 'background'):
        mask = np.zeros(shape, np.uint8)
        for polygon in regions[kind]:
            points = np.asarray(polygon, dtype=float)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                    or not np.isfinite(points).all() or (points < 0).any()
                    or (points >= reference).any()):
                raise ValueError('polygon needs at least 3 in-bounds [x, y] points')
            native = np.rint(points * [width, height] / reference).astype(np.int32)
            native = np.minimum(native, [width - 1, height - 1])
            cv2.fillPoly(mask, [native], 1)
        if not mask.any():
            raise ValueError(f'{kind} regions are empty')
        masks.append(mask.astype(bool))
    if np.any(masks[0] & masks[1]):
        raise ValueError('tissue and background regions overlap')
    return tuple(masks)


def compare(config_path: Path, output: Path) -> list[dict]:
    """Save numeric evidence and an overlay/histogram report for manual QA."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    config = json.loads(config_path.read_text(encoding='utf-8'))
    entries = config['images']
    if len(entries) < 2:
        raise ValueError('provide at least two images')
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(entries), 2, figsize=(15, 5 * len(entries)), squeeze=False)
    rows, provenance = [], []
    for index, entry in enumerate(entries):
        path = Path(entry['path'])
        if not path.is_absolute():
            path = config_path.parent / path
        path = path.resolve()
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'cannot read image: {path}')
        tissue, background = region_masks(image.shape[:2], entry)
        channels = {
            'gray': cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
            'saturation': cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1],
            'lab_b': cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 2],
        }
        for name, channel in channels.items():
            for bins in (32, 64, 128, 256):
                rows.append(dict(label=entry['label'], channel=name, bins=bins,
                                 gcnr=gcnr(channel[tissue], channel[background], bins),
                                 tissue_pixels=int(tissue.sum()),
                                 background_pixels=int(background.sum())))
        # One thumbnail carries the same masks actually used for measurement.
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        scale = min(1, 1200 / image.shape[1])
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        overlay = cv2.resize(rgb, size)
        for mask, color in ((tissue, (0, 255, 80)), (background, (255, 60, 230))):
            small = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, color, 2)
        axes[index, 0].imshow(overlay)
        roi_y, roi_x = np.where(tissue | background)
        padding = .08 * max(size)
        axes[index, 0].set_xlim(
            max(0, roi_x.min() * scale - padding),
            min(size[0], roi_x.max() * scale + padding))
        axes[index, 0].set_ylim(
            min(size[1], roi_y.max() * scale + padding),
            max(0, roi_y.min() * scale - padding))
        axes[index, 0].set_title(f"{entry['label']}: green = tissue, pink = wax")
        axes[index, 0].axis('off')
        gray = channels['gray']
        for mask, label, color in ((tissue, 'Tissue', '#159447'), (background, 'Wax', '#c32db1')):
            hist, edges = np.histogram(gray[mask], bins=64, range=(0, 256))
            axes[index, 1].stairs(hist / hist.sum(), edges, label=label, color=color)
        scores = {r['channel']: r['gcnr'] for r in rows
                  if r['label'] == entry['label'] and r['bins'] == 64}
        score_text = ', '.join(f'{key}={value:.3f}' for key, value in scores.items())
        axes[index, 1].set_title('gCNR (64 bins): ' + score_text)
        axes[index, 1].set_xlabel('Grayscale intensity (native 8-bit pixels)')
        axes[index, 1].set_ylabel('Probability per bin')
        axes[index, 1].legend()
        provenance.append(dict(**entry, resolved_path=str(path), width=image.shape[1],
                               height=image.shape[0],
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    fig.suptitle('Manual interior-patch comparison, not segmentation accuracy\n'
                 'Higher gCNR = less tissue/wax overlap. '
                 'Confirm regions before choosing lighting.')
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(output / 'comparison.png', dpi=140)
    plt.close(fig)
    with (output / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    saved_regions = json.dumps({'images': provenance}, indent=2)
    (output / 'regions.json').write_text(saved_regions, encoding='utf-8')
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        rows = compare(args.regions.resolve(), args.output.resolve())
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'error: {error}\n')
    for row in rows:
        if row['bins'] == 64:
            print(f"{row['label']:12} {row['channel']:12} gCNR={row['gcnr']:.6f}")
    print(f'Report: {args.output.resolve() / "comparison.png"}')


if __name__ == '__main__':
    main()
