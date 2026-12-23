"""SQLite schema and upgrades for durable capture sessions."""
import sqlite3

_LEDGER = """
CREATE TABLE IF NOT EXISTS request_ledger (
    request_id          TEXT NOT NULL,
    method               TEXT NOT NULL,
    session_number       INTEGER NOT NULL,
    request_fingerprint  TEXT NOT NULL,
    response_json        TEXT NOT NULL,
    status               TEXT NOT NULL,
    recorded_at          TEXT NOT NULL,
    PRIMARY KEY (session_number, method, request_id)
);
"""

_SCHEMA = f"""
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS sessions (
    session_number INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL UNIQUE,
    phase TEXT NOT NULL,
    slide_recovery_state TEXT NOT NULL DEFAULT 'waiting',
    finalized_at TEXT,
    last_finalization_error TEXT
);
CREATE TABLE IF NOT EXISTS sets (
    session_number INTEGER NOT NULL,
    block_id TEXT NOT NULL,
    capture_id TEXT,
    capture_path TEXT,
    checksum TEXT,
    preprocessing_status TEXT NOT NULL DEFAULT 'awaiting_capture',
    profile_enabled INTEGER NOT NULL DEFAULT 0,
    profile_queued_ns INTEGER,
    preprocessing_metadata TEXT,
    mask_path TEXT,
    qc_path TEXT,
    failure_reason TEXT,
    dismissed_at TEXT,
    unusable_reason TEXT,
    slide_capture_id TEXT,
    verdict TEXT,
    score REAL,
    decision_stage TEXT,
    decision_reason TEXT,
    decided_at TEXT,
    PRIMARY KEY (session_number, block_id),
    UNIQUE (capture_id),
    FOREIGN KEY (session_number) REFERENCES sessions(session_number)
);
CREATE TABLE IF NOT EXISTS receipts (
    capture_id TEXT PRIMARY KEY,
    checksum TEXT NOT NULL,
    session_number INTEGER NOT NULL,
    block_id TEXT NOT NULL
);
{_LEDGER}
CREATE TABLE IF NOT EXISTS slide_captures (
    capture_id TEXT PRIMARY KEY,
    session_number INTEGER NOT NULL,
    captured_at TEXT NOT NULL,
    capture_path TEXT NOT NULL,
    checksum TEXT NOT NULL,
    success INTEGER NOT NULL,
    reason TEXT NOT NULL,
    raw_payload TEXT,
    payload_format TEXT,
    block_id TEXT,
    slide_num TEXT,
    stain TEXT,
    work_order TEXT,  -- lab ID, distinct from the local work_order_id
    email TEXT,
    genotype TEXT,
    engine TEXT,
    symbology TEXT,
    preprocessing TEXT,
    duration_ms REAL NOT NULL,
    attempts_json TEXT NOT NULL,
    verdict TEXT,
    claim_score REAL,
    claim_stage TEXT,
    claim_reason TEXT,
    claim_qc_path TEXT,
    claim_decided_at TEXT,
    FOREIGN KEY (session_number) REFERENCES sessions(session_number)
);
CREATE TABLE IF NOT EXISTS work_orders (
    work_order_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_number INTEGER NOT NULL,
    lifecycle_state TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    verdict_csv_path TEXT,
    contact_sheet_dir TEXT,
    failure_reason TEXT,
    FOREIGN KEY (session_number) REFERENCES sessions(session_number)
);
CREATE TABLE IF NOT EXISTS hybrid_pools (
    work_order_id INTEGER PRIMARY KEY,
    session_number INTEGER NOT NULL,
    frozen_at TEXT NOT NULL,
    block_ids TEXT NOT NULL,
    descriptor_names TEXT NOT NULL,
    candidate_configuration TEXT,
    manifest_path TEXT NOT NULL,
    archive_path TEXT NOT NULL,
    FOREIGN KEY (work_order_id) REFERENCES work_orders(work_order_id),
    FOREIGN KEY (session_number) REFERENCES sessions(session_number)
);
CREATE TABLE IF NOT EXISTS matching_pairs (
    pair_id TEXT PRIMARY KEY,
    session_number INTEGER NOT NULL,
    work_order TEXT NOT NULL,
    block_id TEXT NOT NULL,
    slide_capture_id TEXT NOT NULL,
    pair_source TEXT NOT NULL,
    is_match INTEGER,
    classical_score REAL,
    rank_for_block INTEGER,
    metric TEXT,
    scored_at TEXT,
    FOREIGN KEY (session_number) REFERENCES sessions(session_number)
);
CREATE TABLE IF NOT EXISTS capture_notes (
    session_number INTEGER NOT NULL,
    capture_id TEXT NOT NULL,
    block_id TEXT,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_number) REFERENCES sessions(session_number)
);
CREATE INDEX IF NOT EXISTS matching_pairs_wo
    ON matching_pairs(session_number, work_order);
"""

# Older databases can predate any of these fields. NULL job_state means
# no retrieval job. NULL ranking fields mean no comparison was possible.
_UPGRADES = {
    "sets": (
        "failure_reason TEXT",
        "dismissed_at TEXT",
        "unusable_reason TEXT",
        "slide_capture_id TEXT",
        "verdict TEXT",
        "score REAL",
        "decision_stage TEXT",
        "decision_reason TEXT",
        "decided_at TEXT",
        "work_order_id INTEGER REFERENCES work_orders(work_order_id)",
        "profile_enabled INTEGER NOT NULL DEFAULT 0",
        "profile_queued_ns INTEGER",
    ),
    "sessions": (
        "slide_recovery_state TEXT NOT NULL DEFAULT 'waiting'",
        "finalized_at TEXT",
        "last_finalization_error TEXT",
        "session_mode TEXT NOT NULL DEFAULT 'normal'",
    ),
    "hybrid_pools": (
        "candidate_configuration TEXT",
    ),
    "slide_captures": (
        "verdict TEXT",
        "claim_score REAL",
        "claim_stage TEXT",
        "claim_reason TEXT",
        "claim_qc_path TEXT",
        "claim_decided_at TEXT",
        "work_order_id INTEGER REFERENCES work_orders(work_order_id)",
        "top_block TEXT",
        "near_miss_blocks TEXT",
        "top_score REAL",
        "runner_up_score REAL",
        "match_margin REAL",
        "job_state TEXT",
        "candidate_selection_json TEXT",
        "shadow_comparison_json TEXT",
        "priority INTEGER",
        "profile_enabled INTEGER NOT NULL DEFAULT 0",
        "profile_queued_ns INTEGER",
        "profile_current_stage TEXT",
        "profile_stage_ms_json TEXT",
        "profile_total_ms INTEGER",
        "profile_shadow INTEGER",
    ),
}


def initialize(db: sqlite3.Connection) -> None:
    """Run before job recovery, using a connection with sqlite3.Row results."""
    pools = {row["name"] for row in db.execute("PRAGMA table_info(hybrid_pools)")}
    if pools and "work_order_id" not in pools:
        # Legacy development pools were session-wide and cannot identify a bracket.
        db.execute("DROP TABLE hybrid_pools")
    db.executescript(_SCHEMA)

    ledger = db.execute("PRAGMA table_info(request_ledger)")
    if [row["name"] for row in ledger if row["pk"]] == ["request_id"]:
        db.executescript(f"""
            ALTER TABLE request_ledger RENAME TO request_ledger_legacy;
            {_LEDGER}
            INSERT INTO request_ledger SELECT * FROM request_ledger_legacy;
            DROP TABLE request_ledger_legacy;
        """)

    for table, declarations in _UPGRADES.items():
        columns = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
        for declaration in declarations:
            if declaration.split()[0] not in columns:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {declaration}")
