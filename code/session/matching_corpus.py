from __future__ import annotations


PAIRS_CSV_COLUMNS = (
    "pair_id",
    "session_number",
    "work_order",
    "block_id",
    "slide_capture_id",
    "pair_source",
    "is_match",
    "classical_score",
    "rank_for_block",
    "metric",
    "scored_at",
    "block_mask_path",
    "slide_mask_path",
)

SPECIMENS_CSV_COLUMNS = (
    "specimen_key",
    "session_number",
    "role",
    "ref_id",
    "mask_path",
    "capture_path",
)


def make_pair_id(session_number: int, block_id: str, slide_capture_id: str) -> str:
    return f"{session_number}|{block_id}|{slide_capture_id}"
