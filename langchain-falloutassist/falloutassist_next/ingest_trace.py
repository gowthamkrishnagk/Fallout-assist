"""One trace per Synapt document: detect, build, clean, queue, trident_ingest, status.

Events are written in the same transaction as the outbox change they describe, so the
trace cannot disagree with the outbox. Langfuse gets a copy at the end of a run; if it is
down the events stay here and are offered again next time, and ingest is not affected.

Never put document text in ``detail``: only keys, hashes, counts, ids and timings.
"""

from __future__ import annotations

import json
import uuid

from . import storage
from .redact import scrub

STAGES = ("detect", "build", "clean", "queue", "review", "trident_ingest", "trident_ingest_status", "expiry")
OK, HELD, WAITING, SKIPPED, ERROR = "ok", "held", "waiting", "skipped", "error"
EXPORT_BATCH = 500


def initialize(db) -> None:
    db.executescript("""
    CREATE TABLE IF NOT EXISTS synapt_ingest_events (
      id TEXT PRIMARY KEY, doc_key TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 0,
      seq INTEGER NOT NULL, stage TEXT NOT NULL, status TEXT NOT NULL,
      elapsed_ms REAL NOT NULL DEFAULT 0, detail_json TEXT NOT NULL DEFAULT '{}',
      created_at TEXT NOT NULL, exported INTEGER NOT NULL DEFAULT 0);
    CREATE INDEX IF NOT EXISTS idx_synapt_ingest_events_doc ON synapt_ingest_events(doc_key, seq);
    CREATE INDEX IF NOT EXISTS idx_synapt_ingest_events_export ON synapt_ingest_events(exported, created_at);
    """)


def safe_error(text: str) -> str:
    """An error for display: identifiers masked and short, since a server may echo the request."""
    return scrub(str(text or ""))[:200]


def record(db, doc_key: str, version: int, stage: str, status: str, elapsed_ms: float = 0.0,
           **detail) -> None:
    if stage not in STAGES:
        raise ValueError(f"Unknown ingest stage: {stage}")
    last = db.execute("SELECT MAX(seq) AS n FROM synapt_ingest_events WHERE doc_key=?", (doc_key,)).fetchone()
    db.execute("INSERT INTO synapt_ingest_events(id,doc_key,version,seq,stage,status,elapsed_ms,detail_json,created_at) "
               "VALUES (?,?,?,?,?,?,?,?,?)",
               (uuid.uuid4().hex, doc_key, version, int(last["n"] or 0) + 1, stage, status,
                round(float(elapsed_ms), 1), json.dumps(detail, default=str, ensure_ascii=False), storage.utc_now()))


def _event(row) -> dict:
    item = dict(row)
    item["detail"] = json.loads(item.pop("detail_json") or "{}")
    return item


def last_event(db, doc_key: str) -> dict | None:
    row = db.execute("SELECT * FROM synapt_ingest_events WHERE doc_key=? ORDER BY seq DESC LIMIT 1",
                     (doc_key,)).fetchone()
    return _event(row) if row else None


def events(doc_key: str) -> list[dict]:
    with storage.connect() as db:
        return [_event(r) for r in db.execute(
            "SELECT version,seq,stage,status,elapsed_ms,detail_json,created_at FROM synapt_ingest_events "
            "WHERE doc_key=? ORDER BY seq", (doc_key,)).fetchall()]


def export_to_langfuse(client=None, limit: int = EXPORT_BATCH) -> int:
    """Copy new events to Langfuse, one trace per document version. Returns how many were handed over."""
    with storage.connect() as db:
        rows = [_event(r) for r in db.execute(
            "SELECT * FROM synapt_ingest_events WHERE exported=0 ORDER BY created_at, doc_key, seq LIMIT ?",
            (limit,)).fetchall()]
    if not rows:
        return 0
    from langfuse import propagate_attributes
    if client is None:
        from .tracing import client as langfuse_client
        client = langfuse_client()
        if not client.auth_check():          # flush() hides connection errors, so ask first
            raise RuntimeError("Langfuse did not accept the connection")
    for row in rows:
        trace = client.create_trace_id(seed=f"synapt-ingest:{row['doc_key']}:v{row['version']}")
        with propagate_attributes(trace_name=f"synapt-ingest {row['doc_key']} v{row['version']}",
                                  session_id="synapt-ingest", tags=["synapt-ingest"]):
            # Events carry the recorded time: the copy is made after the step itself.
            client.create_event(trace_context={"trace_id": trace}, name=row["stage"],
                                level="ERROR" if row["status"] == ERROR else
                                      "WARNING" if row["status"] in (HELD, WAITING) else "DEFAULT",
                                status_message=row["status"],
                                metadata={**row["detail"], "status": row["status"], "step": row["seq"],
                                          "elapsed_ms": row["elapsed_ms"], "recorded_at": row["created_at"]})
    client.flush()
    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        db.executemany("UPDATE synapt_ingest_events SET exported=1 WHERE id=?", [(r["id"],) for r in rows])
    return len(rows)
