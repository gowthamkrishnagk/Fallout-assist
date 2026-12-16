"""Knowledge writer: send resolved Jira tickets to Synapt from 8022, without the 8010 index.

Source: ``ticket_index`` — 8022's own copy of the 8010 index metadata, built from Jira
with the 8010 ingest code copied verbatim, so every record (and every rendered SOP)
is exactly what the 8010 index and its hourly ``synapt_sync`` produced.

Each run, under the ``knowledge_writer`` lease:

  1. sync     Jira → ``ticket_index`` (windowed by ``knowledge_writer_window_minutes``;
              the first run, and ``--full``, read the whole JQL and prune).
  2. enqueue  tickets whose records changed since the last run (watermark on
              ``synced_at``) and were updated at or after the cut-off (the
              synapt_sync rule). ``synapt_export.best_per_ticket`` / ``usable`` /
              ``render`` produce the document; it is queued in ``synapt_outbox`` with
              its content hash. Same hash = nothing to do. Before rendering,
              ``synapt_clean`` removes personal data; a record that may still hold a
              name is ``held`` until an admin approves or declines it.
  3. send     (push mode only) queued rows, new tickets before backfill, at most
              ``knowledge_writer_batch`` per run. A 429 stops the batch and schedules
              the row for the time Synapt names; a missing grant stops the batch; any
              other error backs off and, after MAX_ATTEMPTS, marks the row dead.
  4. confirm  accepted rows through ``trident_ingest_status``: ``indexed`` or
              ``rejected``. Until then "accepted" only means Synapt took the job.

Synapt cannot update or delete a document. An edited resolution is therefore sent as
a new version with its own filename (``SAC-1.v2.md``); the old text stays in Synapt.
That is safe for retrieval because Synapt is a finder only: the verifier keeps one
candidate per ticket key and re-reads the ticket from live Jira before any use.

Two context providers, each with its own id under Connections. An empty id sends nothing:

  tickets  expire ``synapt_ticket_ttl_days`` after the ticket was resolved (0 = never).
           Synapt takes a number of days with each document and fixes the expiry then,
           so ttl_days is worked out at send time and a later change reaches only
           documents sent after it.
  SOPs     every uploaded document, split into parts that each carry the SOP's name,
           failed step and error. Always sent with has_ttl=false: Synapt's own default
           is to expire a document after 30 days. An SOP is current while it exists in
           this application; Synapt keeps deleted ones, and searches ignore them.

When a provider id changes, documents sent to the old provider are queued for the new one.

Modes (setting ``knowledge_writer_mode``): off | dry_run (enqueue and render only,
nothing leaves the host) | push.

  python -m falloutassist_next.knowledge_writer                 # one run in the saved mode
  python -m falloutassist_next.knowledge_writer --dry-run       # never sends
  python -m falloutassist_next.knowledge_writer --push          # sends even if the saved mode is dry_run
  python -m falloutassist_next.knowledge_writer --backfill --limit 500   # queue older tickets (priority 1)
  python -m falloutassist_next.knowledge_writer --import-manifest data/synapt_sync/manifest.json
  python -m falloutassist_next.knowledge_writer --full          # full Jira sync (prunes) before the run
  python -m falloutassist_next.knowledge_writer --status
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
from datetime import datetime, timedelta, timezone
from time import monotonic

from . import ingest_trace as trace
from . import storage, synapt_clean, synapt_export, ticket_index

LEASE = "knowledge_writer"
MODES = ("off", "dry_run", "push")
MAX_ATTEMPTS = 5
PRIORITY_NEW, PRIORITY_SOP, PRIORITY_BACKFILL = 0, 1, 2
PRIORITY_NAMES = {PRIORITY_NEW: "new", PRIORITY_SOP: "SOP", PRIORITY_BACKFILL: "history"}
TICKET, SOP = "ticket", "sop"
PROVIDER_NAMES = {TICKET: "tickets", SOP: "SOPs"}
STATE_SINCE = "knowledge_writer_since"
STATE_WATERMARK = "knowledge_writer_watermark"
STATE_LAST_RUN = "knowledge_writer_last_run"
# Rows in these states are in Synapt (or were, before this table existed).
SENT_STATES = ("accepted", "indexed", "imported")
# Rows in these states never left this host, so new text replaces theirs.
UNSENT_STATES = ("queued", "failed", "held", "declined")
_RETRY_AFTER = re.compile(r"429.*?retry after (\d+)\s*second", re.I | re.S)
_NO_ACCESS = re.compile(r"has no access|HTTP 401|HTTP 403", re.I)
_DONE = {"completed", "complete", "succeeded", "success", "done", "indexed", "processed", "finished"}
_FAILED = {"failed", "failure", "error", "rejected", "cancelled", "canceled", "dead_lettered"}


def initialize(db) -> None:
    db.executescript("""
    CREATE TABLE IF NOT EXISTS synapt_outbox (
      id TEXT PRIMARY KEY, doc_key TEXT NOT NULL, version INTEGER NOT NULL,
      filename TEXT NOT NULL, source_kind TEXT NOT NULL DEFAULT 'ticket',
      priority INTEGER NOT NULL DEFAULT 0, content TEXT NOT NULL,
      content_hash TEXT NOT NULL, source_updated TEXT NOT NULL DEFAULT '',
      status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
      next_attempt_at TEXT NOT NULL DEFAULT '', job_id TEXT NOT NULL DEFAULT '',
      job_json TEXT NOT NULL DEFAULT '', last_error TEXT NOT NULL DEFAULT '',
      created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
      sent_at TEXT NOT NULL DEFAULT '', indexed_at TEXT NOT NULL DEFAULT '',
      UNIQUE(doc_key, content_hash), UNIQUE(doc_key, version));
    CREATE INDEX IF NOT EXISTS idx_synapt_outbox_due ON synapt_outbox(status, priority, created_at);
    """)
    columns = {"clean_version": "INTEGER NOT NULL DEFAULT 0", "hold_reason": "TEXT NOT NULL DEFAULT ''",
               "reviewed_by": "TEXT NOT NULL DEFAULT ''", "provider_id": "TEXT NOT NULL DEFAULT ''",
               "resolved_at": "TEXT NOT NULL DEFAULT ''", "expires_at": "TEXT NOT NULL DEFAULT ''"}
    if isinstance(db, storage.PostgresConnection):
        for name, kind in columns.items():
            db.execute(f"ALTER TABLE synapt_outbox ADD COLUMN IF NOT EXISTS {name} {kind}")
    else:
        present = {row["name"] for row in db.execute("PRAGMA table_info(synapt_outbox)")}
        for name, kind in columns.items():
            if name not in present:
                db.execute(f"ALTER TABLE synapt_outbox ADD COLUMN {name} {kind}")


# ── records → outbox ────────────────────────────────────────────────────────
def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(ts) -> str:
    try:
        return datetime.fromtimestamp(float(ts), timezone.utc).isoformat()
    except (TypeError, ValueError):
        return ""


def _versioned(content: str, version: int) -> str:
    # The hash is taken before this line, so a re-render of the same text is still "unchanged".
    return content if version <= 1 else content.rstrip("\n") + f"\n- Version: {version}\n"


def _filename(key: str, version: int) -> str:
    return f"{key}.md" if version <= 1 else f"{key}.v{version}.md"


def _latest(db, key: str) -> dict | None:
    row = db.execute("SELECT * FROM synapt_outbox WHERE doc_key=? ORDER BY version DESC LIMIT 1",
                     (key,)).fetchone()
    return dict(row) if row else None


def _ttl_days() -> int:
    return int(storage.settings().get("synapt_ticket_ttl_days", 0))


def _resolved_ts(meta: dict) -> float:
    """When the ticket was resolved; its last update when Jira has no such event."""
    resolved = float(meta.get("_resolved_ts") or 0)
    return resolved if resolved > 0 else float(meta.get("updated_ts") or 0)


def _days_left(resolved_at: str, ttl: int) -> int:
    return ttl - max(0, (_now() - datetime.fromisoformat(resolved_at)).days)


def _offer(db, meta: dict, priority: int, report: dict, people: synapt_clean.People, ttl: int = 0) -> None:
    """Clean and render one ticket, then queue it, or hold it for review, unless that text
    is already here or in Synapt. Every change leaves a trace; an unchanged ticket does not."""
    key, changed = meta["key"], _iso(meta.get("updated_ts"))
    synced = meta.get("_synced_at", "")
    latest = _latest(db, key)
    started = monotonic()
    resolved_at = _iso(_resolved_ts(meta))
    ok, reason = synapt_export.usable(meta)
    if ok and ttl and _days_left(resolved_at, ttl) < 1:
        ok, reason = False, f"resolved {ttl} or more days ago"
        if latest and latest["status"] in UNSENT_STATES:
            _update(db, latest["id"], status="expired")
    if not ok:
        report["skipped"][reason] = report["skipped"].get(reason, 0) + 1
        last = trace.last_event(db, key)
        if not last or last["detail"].get("reason") != reason:      # say it once, not every run
            trace.record(db, key, latest["version"] if latest else 0, "build", trace.SKIPPED, reason=reason,
                         ticket_updated=changed)
        return
    original = synapt_export.content_hash(synapt_export.render(meta))
    built = monotonic()
    cleaned, removed = synapt_clean.clean(meta, people)
    doubts = synapt_clean.doubts(cleaned, people)
    content = synapt_export.render(cleaned)
    digest = synapt_export.content_hash(content)
    finished = monotonic()
    if latest and latest["status"] == "imported" and latest["content_hash"] == original:
        # The 8010 sync sent this text before cleaning existed. Synapt cannot delete it and a
        # cleaned copy would not remove it, so report the ticket instead of adding a version.
        if removed or doubts:
            report["sent_before_cleaning"].append(key)
        report["unchanged"] += 1
        return
    same = db.execute("SELECT * FROM synapt_outbox WHERE doc_key=? AND content_hash=?", (key, digest)).fetchone()
    if same and (same["status"] not in UNSENT_STATES or same["clean_version"] >= synapt_clean.CLEAN_VERSION):
        report["unchanged"] += 1
        return
    if len(content) > synapt_export.CONTENT_BUDGET:
        report["over_chunk_budget"].append(f"{key} ({len(content)} chars)")
    for label, count in removed.items():
        report["cleaned"][label] = report["cleaned"].get(label, 0) + count
    status, hold = ("held" if doubts else "queued"), "; ".join(doubts)
    now = storage.utc_now()
    if latest and latest["status"] in UNSENT_STATES:
        # Never sent: replace the waiting text instead of adding a version.
        version, row_id = latest["version"], latest["id"]
        _update(db, row_id, content=_versioned(content, version), content_hash=digest, source_updated=changed,
                priority=min(latest["priority"], priority), status=status, hold_reason=hold, reviewed_by="",
                clean_version=synapt_clean.CLEAN_VERSION, resolved_at=resolved_at, attempts=0, next_attempt_at="", last_error="")
        report["requeued"] += 1
    else:
        # In Synapt already (sent here or by the 8010 sync) with other text: an edited fix.
        version, row_id = (latest["version"] + 1) if latest else 1, uuid.uuid4().hex
        db.execute("""INSERT INTO synapt_outbox
            (id,doc_key,version,filename,source_kind,priority,content,content_hash,source_updated,
             status,hold_reason,clean_version,resolved_at,created_at,updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (row_id, key, version, _filename(key, version), "ticket", priority, _versioned(content, version),
             digest, changed, status, hold, synapt_clean.CLEAN_VERSION, resolved_at, now, now))
        if status == "queued":
            report["queued_versions" if version > 1 else "queued"] += 1
    if status == "held":
        report["held"] += 1
    trace.record(db, key, version, "detect", trace.OK, ticket_updated=changed, ticket_resolved=resolved_at,
                 read_from_jira=synced)
    trace.record(db, key, version, "build", trace.OK, (built - started) * 1000,
                 comment_index=meta.get("comment_index"))
    trace.record(db, key, version, "clean", trace.HELD if doubts else trace.OK, (finished - built) * 1000,
                 removed=removed, rules=synapt_clean.CLEAN_VERSION, **({"reason": hold} if doubts else {}))
    if status == "queued":
        trace.record(db, key, version, "queue", trace.OK, content_hash=digest, characters=len(content),
                     priority=PRIORITY_NAMES.get(priority, "history"))


def reclean(report: dict) -> None:
    """Clean waiting documents again when the cleaning rules are newer than the ones they passed."""
    with storage.connect() as db:
        marks = ",".join("?" * len(UNSENT_STATES))
        rows = {r["doc_key"]: dict(r) for r in db.execute(
            f"SELECT doc_key,id,version,priority,content FROM synapt_outbox WHERE source_kind='ticket' "
            f"AND clean_version<? AND status IN ({marks}) "
            "ORDER BY version", (synapt_clean.CLEAN_VERSION, *UNSENT_STATES)).fetchall()}
    if not rows:
        return
    people, keys, ttl = synapt_clean.People(ticket_index.people()), list(rows), _ttl_days()
    for start in range(0, len(keys), 500):
        batch = keys[start:start + 500]
        best = {m["key"]: m for m in synapt_export.best_per_ticket(ticket_index.records_for_keys(batch))}
        with storage.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for key in batch:
                row = rows[key]
                if key in best:
                    _offer(db, best[key], row["priority"], report, people, ttl)
                    report["recleaned"] += 1
                current = db.execute("SELECT clean_version,status FROM synapt_outbox WHERE id=?",
                                     (row["id"],)).fetchone()
                if current["clean_version"] >= synapt_clean.CLEAN_VERSION:
                    continue
                if current["status"] == "expired":
                    _update(db, row["id"], clean_version=synapt_clean.CLEAN_VERSION)
                elif not row["content"]:
                    # Sent by the 8010 sync, and the ticket is no longer in scope: there is no
                    # text to review and nothing to send to the new provider.
                    _update(db, row["id"], clean_version=synapt_clean.CLEAN_VERSION, status="superseded")
                else:
                    # No usable fix any more, or the ticket left the index (for example, reopened).
                    reason = "the ticket no longer has a usable fix in the index"
                    _update(db, row["id"], status="held", hold_reason=reason,
                            clean_version=synapt_clean.CLEAN_VERSION)
                    trace.record(db, key, row["version"], "clean", trace.HELD, reason=reason)
                    report["held"] += 1


# ── review of held documents ────────────────────────────────────────────────
class ReviewConflict(ValueError):
    """The document is no longer held, or its text changed since the reviewer opened it."""


def review(row_id: str, action: str, actor: str, content_hash: str, content: str | None = None) -> dict:
    """Approve (optionally with corrected text) or decline one held document."""
    if action not in ("approve", "decline"):
        raise ValueError("action must be approve or decline")
    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        found = db.execute("SELECT * FROM synapt_outbox WHERE id=?", (row_id,)).fetchone()
        if not found:
            raise KeyError(row_id)
        row = dict(found)
        if row["status"] != "held" or row["content_hash"] != content_hash:
            raise ReviewConflict("This document changed or was already reviewed. Reload and look again.")
        text, edited = row["content"], False
        if action == "approve" and content is not None and content.strip() != text.strip():
            text, edited = content.strip() + "\n", True
            if not 40 <= len(text) <= 5000:
                raise ValueError("The corrected text must be between 40 and 5,000 characters")
            source = (f"SOP ID: {_sop_id(row['doc_key'])}" if row["source_kind"] == SOP
                      else f"Jira ticket: {row['doc_key']}")
            if source not in text:
                raise ValueError(f"Keep the line with '{source}': searches use it")
        # content_hash stays the hash of our own rendering, so the same ticket text is not
        # queued again over the reviewer's decision; a later edit in Jira is checked afresh.
        _update(db, row_id, status="queued" if action == "approve" else "declined", content=text,
                reviewed_by=actor[:200])
        trace.record(db, row["doc_key"], row["version"], "review", trace.OK if action == "approve" else trace.SKIPPED,
                     decision=action, edited=edited)
        if action == "approve":
            trace.record(db, row["doc_key"], row["version"], "queue", trace.OK, content_hash=content_hash,
                         characters=len(text), priority=PRIORITY_NAMES.get(row["priority"], "history"))
    storage.audit(actor, "synapt_document_reviewed", row["doc_key"],
                  {"decision": action, "version": row["version"], "edited": edited})
    return {"doc_key": row["doc_key"], "version": row["version"],
            "status": "queued" if action == "approve" else "declined"}


def documents(key: str = "", status: str = "", limit: int = 50, with_content: bool = False) -> list[dict]:
    """Outbox rows for the Ops page. Text is included only for held rows, and only when asked."""
    clauses, params = [], []
    for column, value in (("doc_key", key.strip().upper()), ("status", status.strip())):
        if value:
            clauses.append(f"{column}=?")
            params.append(value)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with storage.connect() as db:
        rows = [dict(r) for r in db.execute("SELECT * FROM synapt_outbox" + where +
                                            " ORDER BY updated_at DESC LIMIT ?", (*params, limit)).fetchall()]
    names = ("id", "doc_key", "source_kind", "provider_id", "resolved_at", "expires_at", "version", "filename", "status", "hold_reason", "content_hash", "attempts", "job_id",
             "next_attempt_at", "reviewed_by", "source_updated", "created_at", "sent_at", "indexed_at")
    return [{**{name: row[name] for name in names}, "last_error": trace.safe_error(row["last_error"]),
             "content": row["content"] if with_content and row["status"] == "held" else None} for row in rows]


def where_is(key: str) -> dict:
    """Plain answer to "where is this ticket?", with its trace."""
    key = key.strip().upper()
    rows = documents(key, limit=20)
    with storage.connect() as db:
        read = db.execute("SELECT synced_at FROM ticket_index_state WHERE issue_key=?", (key,)).fetchone()
    steps = trace.events(key)
    if rows:
        newest = max(rows, key=lambda r: r["version"])
        mode = storage.settings().get("knowledge_writer_mode", "off")
        answer = {"queued": "Waiting to be sent." + ("" if mode == "push" else " Sending is switched off."),
                  "failed": "Sending failed; it will be tried again.", "dead": "Sending failed too many times and stopped.",
                  "held": "Held for review: " + newest["hold_reason"] + ".",
                  "declined": "An admin decided not to send it.",
                  "accepted": "Synapt accepted it; not yet confirmed as saved.", "indexed": "Saved in Synapt.",
                  "imported": "Sent by the old hourly sync.", "superseded": "No longer in use here.",
                  "expired": "Expired: past the ticket expiry setting.", "rejected": "Synapt rejected it."}[newest["status"]]
        if newest["status"] in SENT_STATES:
            answer += (f" It should expire on {newest['expires_at'][:10]}." if newest["expires_at"]
                       else " It has no expiry date.")
    elif steps and steps[-1]["status"] == trace.SKIPPED:
        answer = "Not sent: " + steps[-1]["detail"].get("reason", "skipped") + "."
    elif read:
        answer = "Read from Jira but not queued: it was last updated before the start date, or has no usable fix."
    else:
        answer = "Not seen yet: the ticket is not resolved, is outside the Jira query, or has not been read."
    return {"key": key, "answer": answer, "read_from_jira_at": read["synced_at"] if read else "",
            "documents": rows, "trace": steps}


def _new_report() -> dict:
    return {"index": {}, "records_read": 0, "tickets": 0, "queued": 0, "queued_versions": 0,
            "requeued": 0, "unchanged": 0, "before_cutoff": 0, "skipped": {},
            "over_chunk_budget": [], "sent": 0, "rate_limited_until": "", "send_errors": [],
            "dead": 0, "indexed": 0, "rejected": 0, "status_errors": [],
            "held": 0, "recleaned": 0, "retargeted": 0, "expired": 0, "sops": 0, "sops_removed": 0, "cleaned": {}, "sent_before_cleaning": [], "trace_error": ""}


def _cutoff(since: float | None) -> float:
    value = storage.get_state(STATE_SINCE, "")
    if since is not None or not value:
        value = str(since if since is not None else _now().timestamp())   # first run: from now on
        storage.set_state(STATE_SINCE, value)
    return float(value)


def enqueue(report: dict, since: float | None = None) -> dict:
    """Queue tickets whose records changed since the watermark and were updated at or
    after the cut-off: the same "new" rule as synapt_sync (updated_ts >= since)."""
    cutoff = _cutoff(since)
    records = ticket_index.records_since(storage.get_state(STATE_WATERMARK, ""))
    report["records_read"] += len(records)
    watermark = max((r["_synced_at"] for r in records), default="")
    people, ttl = (synapt_clean.People(ticket_index.people()) if records else None), _ttl_days()
    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        held = {r["doc_key"] for r in db.execute("SELECT DISTINCT doc_key FROM synapt_outbox")}
        for meta in synapt_export.best_per_ticket(records):
            report["tickets"] += 1
            if float(meta.get("updated_ts") or 0) < cutoff and meta["key"] not in held:
                report["before_cutoff"] += 1        # history is the backfill's job
                continue
            _offer(db, meta, PRIORITY_NEW, report, people, ttl)
        if watermark:
            db.execute("INSERT INTO app_state(key,value) VALUES (?,?) "
                       "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (STATE_WATERMARK, watermark))
    report["since"] = _iso(cutoff)
    return report


def backfill(limit: int, report: dict | None = None) -> dict:
    """Queue up to ``limit`` tickets updated before the cut-off that the outbox does not hold (priority 1)."""
    report = report or _new_report()
    cutoff = _cutoff(None)
    records = ticket_index.records_since("")
    people, ttl = synapt_clean.People(ticket_index.people()), _ttl_days()
    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        held = {r["doc_key"] for r in db.execute("SELECT DISTINCT doc_key FROM synapt_outbox")}
        candidates = [m for m in synapt_export.best_per_ticket(records)
                      if m["key"] not in held and float(m.get("updated_ts") or 0) < cutoff]
        candidates.sort(key=lambda m: -float(m.get("updated_ts") or 0))   # newest history first
        for meta in candidates:
            if report["queued"] >= limit:
                break
            report["tickets"] += 1
            _offer(db, meta, PRIORITY_BACKFILL, report, people, ttl)
    return report


# ── uploaded SOPs → outbox ──────────────────────────────────────────────────
def _sop_key(document_id: str, part: int) -> str:
    return f"SOP:{document_id}:{part}"


def _sop_id(doc_key: str) -> str:
    return doc_key.split(":")[1]


def _split(text: str, size: int) -> list[str]:
    """Pieces of at most ``size`` characters, cut at a line end, else a space."""
    pieces = []
    while len(text) > size:
        cut = max(text.rfind("\n", size // 2, size), 0) or max(text.rfind(" ", size // 2, size), 0) or size
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    return [piece for piece in (*pieces, text) if piece]


def sop_parts(item: dict, people: synapt_clean.People) -> list[tuple[str, dict, list[str]]]:
    """(text, what was removed, doubts) per part. Every part names its SOP, step and error,
    so a search that finds one part knows which failure it is for."""
    def line(label, value, cap):
        return f"- {label}: {synapt_export._clip(' '.join(str(value).split()), cap)}" if value else ""

    context = item["context"]
    title = synapt_clean.clean_text(" ".join(item["title"].split()), people)[0]
    error = synapt_clean.clean({"error": context.get("error") or ""}, people)[0]["error"]
    head = "\n".join(part for part in (
        f"# SOP: {synapt_export._clip(title, 100)}", f"- SOP ID: {item['id']}",
        line("Failed Step", context.get("step"), 80), line("Error", error, 220),
        line("Order Type", context.get("order_type"), 60), line("Order Reason", context.get("order_reason"), 60)) if part)
    body, removed, _ = synapt_clean.clean_text(item["text_content"], people)
    body = re.sub(r"[ \t]+\n", "\n", synapt_export.scrub(body))
    body = re.sub(r"\n{2,}", "\n", body).strip()
    pieces = _split(body, synapt_export.CONTENT_BUDGET - len(head) - 30)
    return [(f"{head}\n- Part: {number} of {len(pieces)}\n\n{piece}\n", removed if number == 1 else {},
             synapt_clean.doubts({"comment_body": f"{title}\n{piece}"}, people))
            for number, piece in enumerate(pieces, 1)]


def enqueue_sops(report: dict) -> None:
    """Queue every uploaded SOP that is usable; stop sending ones that were removed."""
    from .okf import ineligibility

    with storage.connect() as db:
        items = [dict(r) for r in db.execute(
            "SELECT id,title,text_content,context_json,status,created_at FROM uploaded_documents")]
        latest = {r["doc_key"]: dict(r) for r in db.execute(
            "SELECT id,doc_key,version,status,clean_version,content_hash FROM synapt_outbox "
            "WHERE source_kind='sop' ORDER BY version")}
    kept, people = set(), None
    for item in items:
        item["context"] = json.loads(item.pop("context_json") or "{}")
        mine = [row for key, row in latest.items() if _sop_id(key) == item["id"]]
        if item["status"] != "ready":                           # being indexed again: decide next time
            kept.update(row["doc_key"] for row in mine)
            continue
        if ineligibility(item["context"].get("okf")):
            continue
        if mine and all(row["clean_version"] >= synapt_clean.CLEAN_VERSION for row in mine):
            kept.update(row["doc_key"] for row in mine)         # an upload never changes: nothing to do
            continue
        people = people or synapt_clean.People(ticket_index.people())
        started, parts = monotonic(), sop_parts(item, people)
        elapsed = (monotonic() - started) * 1000
        with storage.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for number, (text, removed, doubts) in enumerate(parts, 1):
                key = _sop_key(item["id"], number)
                kept.add(key)
                _offer_part(db, item, key, number, len(parts), text, removed, doubts, latest.get(key), elapsed)
        report["sops"] += 1
        report["held"] += sum(bool(doubts) for _, _, doubts in parts)
    gone = [row for key, row in latest.items() if key not in kept and row["status"] != "superseded"]
    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        for row in gone:
            _update(db, row["id"], status="superseded", hold_reason="")
            trace.record(db, row["doc_key"], row["version"], "queue", trace.SKIPPED,
                         reason="the SOP was removed here; searches ignore any copy in Synapt")
    report["sops_removed"] += len({_sop_id(row["doc_key"]) for row in gone})


def _offer_part(db, item: dict, key: str, number: int, count: int, text: str, removed: dict, doubts: list[str],
                latest: dict | None, elapsed: float) -> None:
    digest, now = synapt_export.content_hash(text), storage.utc_now()
    status, hold = ("held" if doubts else "queued"), "; ".join(doubts)
    if latest and latest["content_hash"] == digest and latest["status"] not in UNSENT_STATES:
        _update(db, latest["id"], clean_version=synapt_clean.CLEAN_VERSION)      # already sent with this text
        return
    values = {"content": text, "content_hash": digest, "status": status, "hold_reason": hold, "reviewed_by": "",
              "clean_version": synapt_clean.CLEAN_VERSION, "attempts": 0, "next_attempt_at": "", "last_error": ""}
    if latest and latest["status"] in UNSENT_STATES:
        version = latest["version"]
        _update(db, latest["id"], **values)
    else:
        version = latest["version"] + 1 if latest else 1
        row = {"id": uuid.uuid4().hex, "doc_key": key, "version": version, "source_kind": SOP, "priority": PRIORITY_SOP,
               "filename": f"SOP-{item['id']}.p{number}" + (f".v{version}" if version > 1 else "") + ".md",
               "source_updated": item["created_at"], "created_at": now, "updated_at": now, **values}
        db.execute(f"INSERT INTO synapt_outbox ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                   tuple(row.values()))
    trace.record(db, key, version, "build", trace.OK, elapsed if number == 1 else 0, part=number, parts=count)
    trace.record(db, key, version, "clean", trace.HELD if doubts else trace.OK, removed=removed,
                 rules=synapt_clean.CLEAN_VERSION, **({"reason": hold} if doubts else {}))
    if status == "queued":
        trace.record(db, key, version, "queue", trace.OK, content_hash=digest, characters=len(text), priority="SOP")


# ── provider changes and expiry ─────────────────────────────────────────────
def _original_provider() -> str:
    """The provider the 8010 sync sends to, which is where imported rows are."""
    return os.getenv("SYNAPT_PROVIDER_ID", "").strip()


def retarget(report: dict, providers: dict[str, str]) -> None:
    """Queue again what was sent to another provider than the one now configured."""
    marks = ",".join("?" * len(SENT_STATES))
    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        for kind, provider in providers.items():
            if not provider:
                continue
            rows = [dict(r) for r in db.execute(
                f"SELECT id,doc_key,version,status,provider_id FROM synapt_outbox WHERE source_kind=? "
                f"AND status IN ({marks}) ORDER BY version DESC", (kind, *SENT_STATES)).fetchall()]
            for row in rows:
                if (row["provider_id"] or _original_provider()) == provider:
                    continue
                if _latest(db, row["doc_key"])["version"] != row["version"]:
                    _update(db, row["id"], status="superseded")      # only the newest text moves
                    continue
                # An imported row has no text here: clean_version 0 makes reclean render it.
                _update(db, row["id"], status="queued", provider_id="", attempts=0, next_attempt_at="", job_id="",
                        sent_at="", indexed_at="", expires_at="", last_error="",
                        **({"clean_version": 0} if row["status"] == "imported" else {}))
                trace.record(db, row["doc_key"], row["version"], "queue", trace.OK,
                             reason="the Synapt provider changed; this document is sent again")
                report["retargeted"] += 1


def expire(report: dict) -> None:
    """Mark documents whose expiry date has passed. Synapt removes its copy by itself."""
    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        for row in db.execute("SELECT id,doc_key,version,expires_at FROM synapt_outbox WHERE status IN "
                              "('accepted','indexed') AND expires_at<>'' AND expires_at<=?",
                              (_now().isoformat(),)).fetchall():
            _update(db, row["id"], status="expired")
            trace.record(db, row["doc_key"], row["version"], "expiry", trace.OK, expired_on=row["expires_at"])
            report["expired"] += 1


def _expiry(row: dict, ttl: int) -> dict | None:
    """The expiry fields for trident_ingest, or None when a ticket has no days left.
    An SOP never expires, and this is said on every send: Synapt's default is 30 days."""
    if row["source_kind"] == SOP or not ttl:
        return {"has_ttl": False}
    left = _days_left(row["resolved_at"] or row["source_updated"], ttl)
    return {"has_ttl": True, "ttl_days": left} if left > 0 else None


def import_manifest(manifest: dict) -> int:
    """Record documents the 8010 hourly sync already sent. Their hashes are the same
    renderer's, so an unchanged ticket is recognized and never sent twice."""
    count, now = 0, storage.utc_now()
    with storage.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        for key, entry in manifest.items():
            if not isinstance(entry, dict) or not entry.get("pushed") or _latest(db, key):
                continue
            db.execute("""INSERT INTO synapt_outbox
                (id,doc_key,version,filename,source_kind,priority,content,content_hash,status,
                 job_json,created_at,updated_at,sent_at,provider_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (uuid.uuid4().hex, key, 1, f"{key}.md", "ticket", PRIORITY_NEW, "",
                 str(entry.get("hash") or "imported"), "imported",
                 json.dumps(entry.get("job"), default=str)[:4000], now, now,
                 str(entry.get("at") or now), _original_provider()))
            count += 1
    return count


# ── send and confirm ────────────────────────────────────────────────────────
def _job_id(out) -> str:
    """Synapt answers {"accepted": true, "response": [{"job_id": ...}]}, one entry per file."""
    if isinstance(out, list):
        return next((found for item in out if (found := _job_id(item))), "")
    if isinstance(out, dict):
        for name in ("job_id", "ingest_job_id", "ingestion_id", "document_id", "id"):
            if out.get(name):
                return str(out[name])
        for value in out.values():
            if isinstance(value, (dict, list)) and (found := _job_id(value)):
                return found
    return ""


def _update(db, row_id: str, **values) -> None:
    values["updated_at"] = storage.utc_now()
    columns = ",".join(f"{name}=?" for name in values)
    db.execute(f"UPDATE synapt_outbox SET {columns} WHERE id=?", (*values.values(), row_id))


def send(client, batch: int, report: dict, alive=lambda: True, sop_client=None) -> dict:
    """Send due rows, each to its own provider. Both share the batch, because Synapt limits
    the sending client, not the provider. A kind without a client stays in the outbox."""
    now, ttl = _now(), _ttl_days()
    clients = {kind: c for kind, c in ((TICKET, client), (SOP, sop_client)) if c is not None}
    if not clients:
        return report
    with storage.connect() as db:
        due = [dict(r) for r in db.execute(
            "SELECT * FROM synapt_outbox WHERE status IN ('queued','failed') AND next_attempt_at<=? "
            f"AND clean_version>=? AND source_kind IN ({','.join('?' * len(clients))}) "
            "ORDER BY priority, created_at LIMIT ?",
            (now.isoformat(), synapt_clean.CLEAN_VERSION, *clients, batch)).fetchall()]
    for row in due:
        if not alive():
            report["send_errors"].append("stopped: lease lost")
            break
        args = synapt_export.ingest_args({"key": row["doc_key"]}, row["content"])
        args["filename"] = row["filename"]
        kind, target, expiry = row["source_kind"], clients[row["source_kind"]], _expiry(row, ttl)
        if expiry is None:
            with storage.connect() as db:
                _update(db, row["id"], status="expired")
                trace.record(db, row["doc_key"], row["version"], "trident_ingest", trace.SKIPPED,
                             reason=f"resolved {ttl} or more days ago")
            report["expired"] += 1
            continue
        args.update(expiry)
        started, attempt = monotonic(), row["attempts"] + 1

        def note(db, status, **detail):
            trace.record(db, row["doc_key"], row["version"], "trident_ingest", status,
                         (monotonic() - started) * 1000, attempt=attempt, filename=row["filename"], provider=PROVIDER_NAMES[kind],
                         content_hash=row["content_hash"], **detail)
        try:
            out = target.call("trident_ingest", args, allow_write=True)
        except Exception as exc:  # classified below; every outcome is written to the row
            text = str(exc)
            limited = _RETRY_AFTER.search(text)
            with storage.connect() as db:
                if limited:
                    until = (_now() + timedelta(seconds=int(limited.group(1)) + 2)).isoformat()
                    _update(db, row["id"], next_attempt_at=until, last_error="rate limited (429)")
                    report["rate_limited_until"] = until
                    note(db, trace.WAITING, reason="Synapt rate limit (429)", retry_at=until)
                    break                               # one budget: the rest wait too
                attempts = attempt
                if _NO_ACCESS.search(text):
                    _update(db, row["id"], status="failed", attempts=attempts, last_error=text[:500],
                            next_attempt_at=(_now() + timedelta(hours=1)).isoformat())
                    report["send_errors"].append("stopped: the Synapt client lacks ingest access")
                    note(db, trace.ERROR, reason="the Synapt client lacks ingest access")
                    break
                if attempts >= MAX_ATTEMPTS:
                    _update(db, row["id"], status="dead", attempts=attempts, last_error=text[:500])
                    report["dead"] += 1
                else:
                    wait = min(60 * 2 ** attempts, 3600)
                    _update(db, row["id"], status="failed", attempts=attempts, last_error=text[:500],
                            next_attempt_at=(_now() + timedelta(seconds=wait)).isoformat())
                note(db, trace.ERROR, reason=trace.safe_error(text), gave_up=attempts >= MAX_ATTEMPTS)
                report["send_errors"].append(f"{row['doc_key']}: {text[:200]}")
            continue
        with storage.connect() as db:
            _update(db, row["id"], status="accepted", attempts=row["attempts"] + 1, last_error="",
                    job_id=_job_id(out), job_json=json.dumps(out, default=str)[:4000],
                    sent_at=storage.utc_now(), provider_id=getattr(target, "provider_id", "") or "",
                    expires_at=(_now() + timedelta(days=expiry["ttl_days"])).isoformat() if expiry["has_ttl"] else "")
            note(db, trace.OK, job_id=_job_id(out), result="job accepted",
                 expires_in_days=expiry.get("ttl_days", "never"))
        report["sent"] += 1
    return report


def _remote_state(out) -> str:
    if isinstance(out, dict):
        for name in ("status", "state", "job_status"):
            value = out.get(name)
            if isinstance(value, str):
                return value.strip().lower()
        for value in out.values():
            if isinstance(value, dict) and (found := _remote_state(value)):
                return found
    return ""


def confirm(client, report: dict, limit: int = 25, sop_client=None) -> dict:
    """Ask Synapt how accepted ingest jobs ended. Unknown answers leave the row accepted."""
    clients = {kind: c for kind, c in ((TICKET, client), (SOP, sop_client)) if c is not None}
    if not clients:
        return report
    with storage.connect() as db:
        # Newest first: Synapt forgets old jobs, and those must not block the rest.
        rows = [dict(r) for r in db.execute(
            "SELECT id,doc_key,version,job_id,source_kind FROM synapt_outbox WHERE status='accepted' AND job_id<>'' "
            f"AND source_kind IN ({','.join('?' * len(clients))}) ORDER BY sent_at DESC LIMIT ?",
            (*clients, limit)).fetchall()]
    for row in rows:
        started = monotonic()

        def note(db, status, **detail):
            trace.record(db, row["doc_key"], row["version"], "trident_ingest_status", status,
                         (monotonic() - started) * 1000, job_id=row["job_id"], **detail)
        try:
            out = clients[row["source_kind"]].call("trident_ingest_status", {"job_id": row["job_id"]})
        except Exception as exc:
            with storage.connect() as db:
                last = trace.last_event(db, row["doc_key"])
                if not last or (last["stage"], last["status"]) != ("trident_ingest_status", trace.ERROR):
                    note(db, trace.ERROR, reason=trace.safe_error(exc))      # once, not every run
            report["status_errors"].append(f"{row['doc_key']}: {str(exc)[:200]}")
            if len(report["status_errors"]) >= 3:
                break                                   # the tool or its arguments are wrong; stop early
            continue
        state = _remote_state(out)
        with storage.connect() as db:
            if state in _DONE:
                _update(db, row["id"], status="indexed", indexed_at=storage.utc_now())
                note(db, trace.OK, result="indexed")
                report["indexed"] += 1
            elif state in _FAILED:
                _update(db, row["id"], status="rejected",
                        last_error=json.dumps(out, default=str)[:500])
                note(db, trace.ERROR, result="rejected", reason=trace.safe_error(json.dumps(out, default=str)))
                report["rejected"] += 1
    return report


# ── run ─────────────────────────────────────────────────────────────────────
def run_once(mode: str | None = None, since: float | None = None, client=None,
             full: bool = False, plugin=None, sop_client=None) -> dict:
    from . import synapt
    from .leases import HeldLease

    settings = storage.settings()
    mode = mode or settings.get("knowledge_writer_mode", "off")
    if mode not in MODES:
        raise ValueError(f"knowledge_writer_mode must be one of {', '.join(MODES)}")
    report = _new_report()
    report.update(mode=mode, ran_at=storage.utc_now())
    if mode == "off":
        return report
    lease = HeldLease(LEASE)
    if not lease.acquire():
        report["send_errors"].append("another knowledge writer run holds the lease")
        return report
    try:
        first = ticket_index.needs_full_sync()
        providers = {TICKET: synapt.ticket_provider(), SOP: synapt.sop_provider()}
        window = int(settings.get("knowledge_writer_window_minutes", 180))
        report["index"] = ticket_index.sync(full=full or first, since_minutes=None if (full or first) else window,
                                            plugin=plugin, alive=lease.alive)
        enqueue(report, since)
        if providers[SOP]:
            enqueue_sops(report)
        expire(report)
        retarget(report, providers)
        reclean(report)
        if mode == "push":
            if client is None and sop_client is None:
                if not synapt.has_credentials():
                    report["send_errors"].append("Synapt credentials are not configured")
                elif not any(providers.values()):
                    report["send_errors"].append("No Synapt provider ID is set under Connections")
                else:
                    client = synapt.client(providers[TICKET]) if providers[TICKET] else None
                    sop_client = synapt.client(providers[SOP]) if providers[SOP] else None
            send(client, int(settings.get("knowledge_writer_batch", 20)), report, lease.alive, sop_client)
            confirm(client, report, sop_client=sop_client)
    finally:
        lease.release()
    if settings.get("langfuse_enabled"):
        try:
            trace.export_to_langfuse()
        except Exception as exc:     # a copy only: the events are safe here and are offered again
            report["trace_error"] = type(exc).__name__
    report["outbox"] = counts()
    storage.set_state(STATE_LAST_RUN, json.dumps(report, default=str))
    storage.audit("knowledge_writer", "knowledge_writer_run", "synapt",
                  {name: report[name] for name in ("mode", "tickets", "queued", "queued_versions", "held", "sops", "retargeted", "expired", "sent",
                                                   "indexed", "rejected", "dead")}
                  | {"errors": len(report["send_errors"]) + len(report["status_errors"])})
    return report


def counts() -> dict:
    with storage.connect() as db:
        rows = db.execute("SELECT status, COUNT(*) AS n FROM synapt_outbox GROUP BY status").fetchall()
        oldest = db.execute("SELECT MIN(created_at) AS t FROM synapt_outbox "
                            "WHERE status IN ('queued','failed')").fetchone()
        unconfirmed = db.execute("SELECT MIN(sent_at) AS t FROM synapt_outbox "
                                 "WHERE status='accepted'").fetchone()
    result = {row["status"]: row["n"] for row in rows}
    result["oldest_waiting_at"] = oldest["t"] or ""
    result["oldest_unconfirmed_at"] = unconfirmed["t"] or ""
    return result


def provider_status() -> dict:
    """For each provider: its id, its expiry, and how many documents are in which state."""
    from . import synapt
    with storage.connect() as db:
        rows = [dict(r) for r in db.execute(
            "SELECT source_kind,status,COUNT(*) AS n,MIN(NULLIF(expires_at,'')) AS next_expiry "
            "FROM synapt_outbox GROUP BY source_kind,status").fetchall()]
    result = {}
    for kind, provider in ((TICKET, synapt.ticket_provider()), (SOP, synapt.sop_provider())):
        mine = [row for row in rows if row["source_kind"] == kind]
        result[PROVIDER_NAMES[kind]] = {
            "provider_id": provider, "expires_after_days": _ttl_days() if kind == TICKET else 0,
            "states": {row["status"]: row["n"] for row in mine},
            "next_expiry": min((row["next_expiry"] for row in mine if row["status"] in SENT_STATES
                                and row["next_expiry"]), default="")}
    return result


def status() -> dict:
    """Operator view: mode, outbox counts and the last run's report."""
    raw = storage.get_state(STATE_LAST_RUN, "")
    try:
        last = json.loads(raw) if raw else None
    except ValueError:
        last = None
    since = storage.get_state(STATE_SINCE, "")
    return {"mode": storage.settings().get("knowledge_writer_mode", "off"), "outbox": counts(),
            "providers": provider_status(), "ticket_index": ticket_index.counts(),
            "since": datetime.fromtimestamp(float(since), timezone.utc).isoformat() if since else "",
            "watermark": storage.get_state(STATE_WATERMARK, ""), "last_run": last}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--push", action="store_true", help="send to Synapt for this run")
    group.add_argument("--dry-run", action="store_true", help="enqueue and render only; never send")
    parser.add_argument("--since", help="ISO time; resets the cut-off for new resolutions")
    parser.add_argument("--backfill", action="store_true", help="queue tickets resolved before the cut-off")
    parser.add_argument("--limit", type=int, default=500, help="backfill: most tickets to queue")
    parser.add_argument("--import-manifest", help="manifest.json of the retired 8010 sync")
    parser.add_argument("--full", action="store_true", help="full Jira sync of the ticket index first")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    storage.initialize()
    if args.status:
        print(json.dumps(status(), indent=1, default=str))
        return 0
    if args.import_manifest:
        with open(args.import_manifest, encoding="utf-8") as handle:
            print(json.dumps({"imported": import_manifest(json.load(handle))}))
        return 0
    if args.backfill:
        print(json.dumps(backfill(args.limit), indent=1, default=str))
        return 0
    since = None
    if args.since:
        try:
            parsed = datetime.fromisoformat(args.since)
        except ValueError:
            parser.error("--since must be an ISO time")
        since = (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp()
    mode = "push" if args.push else "dry_run" if args.dry_run else None
    report = run_once(mode, since, full=args.full)
    print(json.dumps(report, indent=1, default=str))
    return 1 if report["send_errors"] or report["dead"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
