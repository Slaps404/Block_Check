"""Contact sheet of production block-mask outlines, sorted worst-first.

Runs ``prepare_specimen(path, "block")`` on every block PNG in one or more
folders, caches each mask, and draws one tile per block:

    green  = this run's mask outline
    yellow = cassette window from ``find_cassette_window``
    red    = ``--before-masks`` outline, when given (for before/after review)

Order is a review aid, not a quality metric: preparation failures first, then
ascending mask area as a fraction of the cassette window (under-segmentation
is the dominant failure on blue-cassette captures).

Usage:
    venv/bin/python tools/visual_audit/block_mask_contact_sheet.py \\
        --input-dir ~/Downloads/Training/session_000218_blocks \\
        --input-dir ~/Downloads/Training/session_000225_blocks \\
        --out-dir outputs/block_mask_audit/training_before
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from block.roi_mask import find_cassette_bbox, find_cassette_window  # noqa: E402
from session.preparation import PreparedSpecimen, prepare_specimen  # noqa: E402
from verify.scale import block_pixel_scale_for  # noqa: E402

TILE_W = 480
COLUMNS = 6
_ID_RE = re.compile(r"block_([0-9A-Za-z]+)")


def block_label(path: Path) -> str:
    match = _ID_RE.search(path.stem)
    return match.group(1) if match else path.stem


def _prepare_one(path: Path) -> dict:
    bgr = cv2.imread(str(path))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    scale = block_pixel_scale_for(bgr.shape[1])
    value = bgr.max(axis=2)
    window = find_cassette_window(gray, pixel_scale=scale, value=value)
    bbox = find_cassette_bbox(gray, pixel_scale=scale, value=value)
    result = prepare_specimen(path, "block")
    if isinstance(result, PreparedSpecimen):
        mask = result.mask
        status = "ok"
    else:
        mask = np.zeros(gray.shape, np.uint8)
        status = result.reason
    return {"path": path, "window": window, "bbox": bbox, "mask": mask,
            "status": status}


def _tile(row: dict, before: np.ndarray | None) -> np.ndarray:
    bgr = cv2.imread(str(row["path"]))
    h, w = bgr.shape[:2]
    x, y, bw, bh = row["bbox"] or (0, 0, w, h)
    pad = int(0.04 * max(bw, bh))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    scale = TILE_W / (x1 - x0)
    crop = cv2.resize(bgr[y0:y1, x0:x1], None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA)

    def outline(mask: np.ndarray, color: tuple[int, int, int]) -> None:
        small = cv2.resize(mask[y0:y1, x0:x1], (crop.shape[1], crop.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(small, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(crop, cnts, -1, color, 2)

    if row["window"] is not None:
        wx, wy, ww, wh = row["window"]
        p0 = (int((wx - x0) * scale), int((wy - y0) * scale))
        p1 = (int((wx + ww - x0) * scale), int((wy + wh - y0) * scale))
        cv2.rectangle(crop, p0, p1, (0, 230, 255), 1)
    if before is not None:
        outline(before, (0, 0, 255))
    outline(row["mask"], (0, 255, 0))
    text = f"{block_label(row['path'])} {row['frac']:.3f}"
    if row["status"] != "ok":
        text += " FAIL"
    cv2.rectangle(crop, (0, 0), (crop.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(crop, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    return crop


def _sheet(tiles: list[np.ndarray]) -> np.ndarray:
    tile_h = max(t.shape[0] for t in tiles)
    rows = []
    for start in range(0, len(tiles), COLUMNS):
        chunk = tiles[start:start + COLUMNS]
        padded = [cv2.copyMakeBorder(t, 0, tile_h - t.shape[0], 0, 0,
                                     cv2.BORDER_CONSTANT, value=0)
                  for t in chunk]
        padded += [np.zeros_like(padded[0])] * (COLUMNS - len(padded))
        rows.append(np.hstack(padded))
    return np.vstack(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, action="append",
                        required=True)
    parser.add_argument("--glob", default="*block_*.png")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--before-masks", type=Path, default=None,
                        help="masks/ folder from an earlier run of this tool")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    paths = sorted(p for d in args.input_dir for p in d.expanduser()
                   .glob(args.glob))
    mask_dir = args.out_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_prepare_one, paths))

    for row in rows:
        win = row["window"]
        win_area = win[2] * win[3] if win else row["mask"].size
        row["frac"] = np.count_nonzero(row["mask"]) / win_area
        cv2.imwrite(str(mask_dir / f"{row['path'].stem}.png"), row["mask"])
    rows.sort(key=lambda r: (r["status"] == "ok", r["frac"]))

    tiles = []
    for row in rows:
        before = None
        if args.before_masks is not None:
            before_path = args.before_masks / f"{row['path'].stem}.png"
            if before_path.exists():
                before = cv2.imread(str(before_path), cv2.IMREAD_GRAYSCALE)
        tiles.append(_tile(row, before))
    cv2.imwrite(str(args.out_dir / "contact_sheet.jpg"), _sheet(tiles),
                [cv2.IMWRITE_JPEG_QUALITY, 88])

    with (args.out_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", "block", "file", "status", "window",
                         "mask_px", "mask_window_frac"])
        for rank, row in enumerate(rows, 1):
            writer.writerow([rank, block_label(row["path"]), row["path"].name,
                             row["status"], row["window"],
                             int(np.count_nonzero(row["mask"])),
                             f"{row['frac']:.4f}"])
    fails = sum(r["status"] != "ok" for r in rows)
    print(f"{len(rows)} blocks, {fails} failures -> {args.out_dir}")


if __name__ == "__main__":
    main()
