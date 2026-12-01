"""Build a claimed-pair manifest from the active compact PNG dataset.

The v3 capture set uses filenames such as:

    block_001_lung_N2_01_HE.png
    block_001_capture_01_lung_N2_01_HE.png
    slide_001_lung_N2_01_HE.png

This builder treats the shared numeric filename id as a temporary dev label.
It records that label source explicitly so filename set ids are not confused
with future barcode-confirmed identity.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

_CODE = Path(__file__).resolve().parents[2] / "code"
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))

from capture_filename import parse_dataset_filename  # noqa: E402

DEFAULT_DATASET = Path("images/pi_images_v3")
DEFAULT_OUTPUT = Path("outputs/manifests/pi_images_v3_manifest.csv")
LABEL_SOURCE_FILENAME_SET_ID = "temporary_filename_set_id"
IDENTITY_SOURCE_NOT_DECODED = "not_decoded"
PROVENANCE_BUILDER = "tools/manifest/build_png_manifest.py"

OUTPUT_COLUMNS = [
    "claim_id",
    "block_path",
    "slide_path",
    "set_id",
    "block_tissue",
    "slide_tissue",
    "slide_no",
    "block_capture_index",
    "slide_capture_index",
    "slide_n_clusters",
    "label_source",
    "block_identity_source",
    "slide_identity_source",
    "block_barcode_id",
    "slide_barcode_block_id",
    "provenance_dataset",
    "provenance_builder",
]


class DatasetContractError(ValueError):
    """Raised when a PNG dataset cannot produce usable manifest rows."""


@dataclass(frozen=True)
class PngSpecimenName:
    path: Path
    role: str
    set_number: str
    tissue: str
    genotype: str
    slide_no: str
    stain: str
    capture_index: str | None = None

    @property
    def set_id(self) -> str:
        return f"set_{self.set_number}"


def parse_png_specimen_name(path: str | Path) -> PngSpecimenName | None:
    """Parse a compact v3 PNG filename, returning None for non-matches."""
    path = Path(path)
    parsed = parse_dataset_filename(path)
    if parsed is None or parsed.style != "compact":
        return None
    return PngSpecimenName(
        path=path,
        role=parsed.role,
        set_number=parsed.set_number,
        tissue=parsed.tissue,
        genotype=parsed.genotype,
        slide_no=parsed.slide_no,
        stain=parsed.stain,
        capture_index=parsed.capture_index,
    )


def build_png_manifest_rows(
    dataset_dir: str | Path,
    *,
    repo_root: str | Path = ".",
) -> list[dict[str, str]]:
    """Return manifest rows for a compact PNG dataset.

    The returned rows are compatible with the production manifest loader and
    include extra provenance columns for descriptor-dataset work.
    """
    dataset_dir = Path(dataset_dir)
    repo_root = Path(repo_root)
    if not dataset_dir.is_dir():
        message = f"PNG dataset path not found: {dataset_dir}"
        raise DatasetContractError(message)

    blocks: dict[str, list[PngSpecimenName]] = {}
    slides: dict[str, list[PngSpecimenName]] = {}

    for path in sorted(dataset_dir.iterdir()):
        if not path.is_file():
            continue
        specimen = parse_png_specimen_name(path)
        if specimen is None:
            continue
        if specimen.role == "block":
            existing = blocks.setdefault(specimen.set_number, [])
            if any(item.capture_index == specimen.capture_index for item in existing):
                raise DatasetContractError(
                    f"duplicate block capture for set_{specimen.set_number}"
                )
            if existing and (
                specimen.capture_index is None
                or any(item.capture_index is None for item in existing)
            ):
                raise DatasetContractError(
                    f"multiple block PNGs for set_{specimen.set_number} "
                    "need capture_N filename metadata"
                )
            existing.append(specimen)
        elif specimen.role == "slide":
            slides.setdefault(specimen.set_number, []).append(specimen)

    rows: list[dict[str, str]] = []
    for set_number in sorted(blocks):
        set_blocks = sorted(
            blocks[set_number],
            key=lambda item: (
                item.capture_index is None,
                int(item.capture_index or 0),
                item.path.name,
            ),
        )
        set_slides = sorted(
            slides.get(set_number, []),
            key=lambda s: (s.slide_no, s.stain, s.path.name),
        )
        if not set_slides:
            continue

        for block in set_blocks:
            for slide in set_slides:
                if block.tissue != slide.tissue:
                    raise DatasetContractError(
                        f"tissue mismatch in set_{set_number}: "
                        f"{block.path.name} vs {slide.path.name}"
                    )
                claim_id = _claim_id(block, slide)
                rows.append({
                    "claim_id": claim_id,
                    "block_path": _relative_posix(block.path, repo_root),
                    "slide_path": _relative_posix(slide.path, repo_root),
                    "set_id": block.set_id,
                    "block_tissue": block.tissue,
                    "slide_tissue": slide.tissue,
                    "slide_no": slide.slide_no,
                    "block_capture_index": block.capture_index or "",
                    "slide_capture_index": slide.capture_index or "",
                    "slide_n_clusters": "",
                    "label_source": LABEL_SOURCE_FILENAME_SET_ID,
                    "block_identity_source": IDENTITY_SOURCE_NOT_DECODED,
                    "slide_identity_source": IDENTITY_SOURCE_NOT_DECODED,
                    "block_barcode_id": "",
                    "slide_barcode_block_id": "",
                    "provenance_dataset": _relative_posix(dataset_dir, repo_root),
                    "provenance_builder": PROVENANCE_BUILDER,
                })

    if not rows:
        raise DatasetContractError(
            f"no usable block/slide PNG rows found in {dataset_dir}"
        )
    return rows


def _claim_id(block: PngSpecimenName, slide: PngSpecimenName) -> str:
    parts = [block.set_id]
    if block.capture_index:
        parts.append(f"capture_{block.capture_index}")
    if slide.capture_index:
        parts.append(f"slide_capture_{slide.capture_index}")
    parts.extend((slide.slide_no, slide.stain))
    return "_".join(parts)


def write_png_manifest(
    dataset_dir: str | Path,
    output_csv: str | Path,
    *,
    repo_root: str | Path = ".",
) -> int:
    """Write a compact PNG manifest and return the number of rows."""
    rows = build_png_manifest_rows(dataset_dir, repo_root=repo_root)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _relative_posix(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help=f"PNG dataset folder (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"Output manifest CSV (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()

    try:
        count = write_png_manifest(args.dataset, args.output)
    except DatasetContractError as exc:
        sys.exit(str(exc))
    print(f"Wrote {count} rows to {args.output}")


if __name__ == "__main__":
    main()
