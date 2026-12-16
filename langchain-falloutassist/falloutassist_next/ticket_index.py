"""8022's own copy of the 8010 ticket index metadata, built from Jira, never from 8010.

The 8010 app stores one record per resolution comment (chunk ``<KEY>_c<j>``) in
Chroma. This module builds the same records with the same code
(``legacy8010.ingest_rules``, ``legacy8010.watable``, ``legacy8010.textclean``,
copied verbatim) from the same Jira request (``/rest/api/2/search/jql``, the same
fields, ``expand=changelog``, 100 per page) and keeps them in this application's
database. No embeddings are stored: the knowledge writer only needs the metadata.

Sync semantics follow ``ingest.ingest_jira``:
  * a ticket whose Jira ``updated`` equals the stored value is skipped;
  * a changed ticket's records are replaced; a ticket with no usable resolution
    comment keeps no records, but its ``updated`` is still recorded;
  * a full-scope run prunes tickets that left the JQL; a windowed run
    (``since_minutes``) only adds ``AND updated >= -Nm`` and never prunes.
"""

from __future__ import annotations

import json
import os
import re

from . import storage
from .legacy8010 import ingest_rules as rules
from .legacy8010 import watable
from .legacy8010.textclean import clean_text

FIELDS = "summary,description,status,comment,resolution,assignee,updated"
LEASE = "ticket_index_8010"


def initialize(db) -> None:
    db.executescript("""
    CREATE TABLE IF NOT EXISTS ticket_index_records (
      chunk_id TEXT PRIMARY KEY, issue_key TEXT NOT NULL, meta_json TEXT NOT NULL,
      updated_ts REAL NOT NULL DEFAULT 0, synced_at TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS idx_ticket_index_records_key ON ticket_index_records(issue_key);
    CREATE INDEX IF NOT EXISTS idx_ticket_index_records_synced ON ticket_index_records(synced_at);
    CREATE TABLE IF NOT EXISTS ticket_index_state (
      issue_key TEXT PRIMARY KEY, issue_updated TEXT NOT NULL, synced_at TEXT NOT NULL);
    """)
    # When the ticket was resolved, for expiry. It is kept beside the records, which stay
    # identical to 8010's. 0 = not read yet (older rows), -1 = Jira has no such event.
    if isinstance(db, storage.PostgresConnection):
        db.execute("ALTER TABLE ticket_index_state ADD COLUMN IF NOT EXISTS resolved_ts REAL NOT NULL DEFAULT 0")
    elif "resolved_ts" not in {row["name"] for row in db.execute("PRAGMA table_info(ticket_index_state)")}:
        db.execute("ALTER TABLE ticket_index_state ADD COLUMN resolved_ts REAL NOT NULL DEFAULT 0")


class _Resource:
    """Attribute access over Jira JSON, as jira-python's Issue gives the 8010 code."""

    def __init__(self, raw: dict) -> None:
        for name, value in raw.items():
            setattr(self, name, _wrap(value))


def _wrap(value):
    if isinstance(value, dict):
        return _Resource(value)
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


def as_issue(raw: dict) -> _Resource:
    return _Resource(raw)


def records_for_issue(issue, server_url: str) -> list[dict]:
    """The metadata ``ingest.ingest_jira`` stores for one issue, chunk by chunk.

    Mirrors the per-ticket block of ingest_jira line for line (display and embedding
    texts are left out: they are not stored as metadata). Returns [(chunk_id, meta)]."""
    updated = str(getattr(issue.fields, "updated", "") or "")
    assignee = getattr(issue.fields, "assignee", None)
    assignee_name = getattr(assignee, "displayName", "") or ""
    summary = issue.fields.summary
    url = f"{server_url}/browse/{issue.key}"
    comments = rules._get_resolution_comments(issue)
    if not comments:
        return []
    error_ctx = rules._extract_error_context(issue)
    clean_sum = rules._clean_for_embed(summary)
    struct = rules._parse_structured_fields(getattr(issue.fields, 'description', '') or '')
    desc_fields = '\n'.join(f"{k}: {v}" for k, v in struct.items())
    order_type = struct.get("Order Type", "")
    order_reason = struct.get("Order Reason", "")
    step_match = re.search(r'Failed\s+Step:\s*([^\n]{5,80}?)(?:\s*$)', clean_sum, re.IGNORECASE)
    step_name = clean_text(step_match.group(1)) if step_match else ''
    out = []
    for j, c in enumerate(comments):
        out.append((f"{issue.key}_c{j}", {
            "source":         "ticket",
            "source_id":      issue.key,
            "key":            issue.key,
            **watable.meta_for(c["body"]),
            "summary":        summary[:200],
            "step":           step_name,
            "error":          error_ctx[:200] if error_ctx else "",
            "description":    desc_fields[:500] if desc_fields else "",
            "order_type":     order_type,
            "order_reason":   order_reason,
            "status":         issue.fields.status.name,
            "url":            url,
            "assignee":       assignee_name,
            "comment_author": c["author"],
            "comment_body":   c["body"][:1000],
            "is_assignee":    str(c["is_assignee"]),
            "comment_index":  j,
            "updated_ts":     rules._to_epoch(updated),
        }))
    return out


def ingest_jql() -> str:
    """KNOWLEDGE_INGEST_JQL (the 8010 app's ``workaround_finder.ingest_jql``), else 8022's own."""
    from .config import config_value
    jql = (os.getenv("KNOWLEDGE_INGEST_JQL", "").strip() or config_value("JIRA_INGEST_JQL") or "").strip()
    if not jql:
        raise RuntimeError("Set KNOWLEDGE_INGEST_JQL (or JIRA_INGEST_JQL) to the 8010 ingest JQL")
    return jql


def _known() -> dict[str, str]:
    with storage.connect() as db:
        return {r["issue_key"]: r["issue_updated"] for r in
                db.execute("SELECT issue_key,issue_updated FROM ticket_index_state")}


def _undated() -> set[str]:
    with storage.connect() as db:
        return {r["issue_key"] for r in db.execute("SELECT issue_key FROM ticket_index_state WHERE resolved_ts=0")}


def needs_full_sync() -> bool:
    """Nothing read yet, or rows from before resolution dates were kept."""
    return not counts()["tickets"] or bool(_undated())


def _replace(key: str, updated: str, records: list, resolved_ts: float = -1) -> None:
    now = storage.utc_now()
    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM ticket_index_records WHERE issue_key=?", (key,))
        for chunk_id, meta in records:
            db.execute("INSERT INTO ticket_index_records(chunk_id,issue_key,meta_json,updated_ts,synced_at) "
                       "VALUES (?,?,?,?,?)", (chunk_id, key, json.dumps(meta, ensure_ascii=False),
                                               float(meta.get("updated_ts") or 0), now))
        db.execute("INSERT INTO ticket_index_state(issue_key,issue_updated,synced_at,resolved_ts) VALUES (?,?,?,?) "
                   "ON CONFLICT(issue_key) DO UPDATE SET issue_updated=excluded.issue_updated,"
                   "synced_at=excluded.synced_at,resolved_ts=excluded.resolved_ts",
                   (key, updated, now, resolved_ts))


def _prune(key: str) -> None:
    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM ticket_index_records WHERE issue_key=?", (key,))
        db.execute("DELETE FROM ticket_index_state WHERE issue_key=?", (key,))


def sync(full: bool = False, since_minutes: int | None = None, plugin=None,
         jql: str | None = None, alive=lambda: True) -> dict:
    """Pull tickets and refresh their records, as ingest.ingest_jira does (without vectors)."""
    if plugin is None:
        from .plugins import JiraPlugin
        plugin = JiraPlugin()
    windowed = (not full) and bool(since_minutes) and since_minutes > 0
    base = jql or ingest_jql()
    if windowed:
        base += f" AND updated >= -{int(since_minutes)}m"
    issues = list(plugin._iter_search(base + " ORDER BY updated DESC", FIELDS, expand="changelog"))
    known = {} if full else _known()
    undated = _undated()
    fetched = {issue["key"] for issue in issues}
    report = {"fetched": len(issues), "changed": 0, "up_to_date": 0, "without_resolution": 0,
              "records": 0, "pruned": 0, "windowed": windowed}
    if not windowed:
        stored = known if not full else _known()
        for key in [k for k in stored if k not in fetched]:
            _prune(key)
            report["pruned"] += 1
    server = plugin.base_url()
    for raw in issues:
        if not alive():
            report["stopped"] = "lease lost"
            break
        issue = as_issue(raw)
        updated = str(getattr(issue.fields, "updated", "") or "")
        if not full and known.get(issue.key) == updated and issue.key not in undated:
            report["up_to_date"] += 1
            continue
        records = records_for_issue(issue, server)
        _replace(issue.key, updated, records, rules._resolution_event(issue)[0] or -1)
        report["changed"] += 1
        report["records"] += len(records)
        report["without_resolution"] += 0 if records else 1
    return report


_RECORDS = ("SELECT r.meta_json,r.synced_at,s.resolved_ts FROM ticket_index_records r "
            "LEFT JOIN ticket_index_state s ON s.issue_key=r.issue_key ")


def _with_dates(row) -> dict:
    """The 8010-shape record plus our own underscore fields, which rendering ignores."""
    return {**json.loads(row["meta_json"]), "_synced_at": row["synced_at"],
            "_resolved_ts": float(row["resolved_ts"] or 0)}


def records_since(synced_after: str = "") -> list[dict]:
    """Stored records of tickets synced after a watermark, as synapt_export input."""
    with storage.connect() as db:
        if synced_after:
            rows = db.execute(_RECORDS + "WHERE r.synced_at > ? ORDER BY r.synced_at", (synced_after,)).fetchall()
        else:
            rows = db.execute(_RECORDS + "ORDER BY r.synced_at").fetchall()
    return [_with_dates(r) for r in rows]


def people() -> set[str]:
    """Everyone who was an assignee or wrote a stored fix: the staff names cleaning removes."""
    with storage.connect() as db:
        rows = db.execute("SELECT meta_json FROM ticket_index_records").fetchall()
    metas = (json.loads(r["meta_json"]) for r in rows)
    return {name for meta in metas for name in (meta.get("assignee"), meta.get("comment_author")) if name}


def records_for_keys(keys: list[str]) -> list[dict]:
    if not keys:
        return []
    with storage.connect() as db:
        marks = ",".join("?" * len(keys))
        rows = db.execute(_RECORDS + f"WHERE r.issue_key IN ({marks})", keys).fetchall()
    return [_with_dates(r) for r in rows]


def counts() -> dict:
    with storage.connect() as db:
        tickets = db.execute("SELECT COUNT(*) AS n FROM ticket_index_state").fetchone()["n"]
        with_records = db.execute("SELECT COUNT(DISTINCT issue_key) AS n FROM ticket_index_records").fetchone()["n"]
        chunks = db.execute("SELECT COUNT(*) AS n FROM ticket_index_records").fetchone()["n"]
        last = db.execute("SELECT MAX(synced_at) AS t FROM ticket_index_state").fetchone()["t"]
    return {"tickets": tickets, "tickets_with_records": with_records, "chunks": chunks,
            "last_synced_at": last or ""}
