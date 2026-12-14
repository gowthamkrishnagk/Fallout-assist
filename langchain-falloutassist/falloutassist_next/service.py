"""Ingestion and Jira scanning with durable leases and idempotency."""

from __future__ import annotations

import hashlib
import json
import uuid

from . import storage
from .leases import HeldLease, lease_state
from .plugins import JiraPlugin, registry
from .workflow import investigate
from .quality import PIPELINE_VERSION, SOURCE_POLICY_VERSION


def _jira() -> JiraPlugin:
    return registry.get("jira")  # type: ignore[return-value]


def _harvest_jira_feedback(item: dict) -> bool:
    raw_vote = item.get("feedback_value", "").strip().casefold()
    vote = ("up" if raw_vote in ("yes", "helpful", "thumbs up", "true") else
            "down" if raw_vote in ("no", "not helpful", "thumbs down", "false") else "")
    if not vote:
        return False
    publication = storage.publication(item["key"])
    investigation = (storage.investigation(publication["investigation_id"])
                     if publication else None)
    if not investigation:
        return False
    sources = json.loads(investigation["source_keys_json"])
    if not sources:
        return False
    candidate = sources[0]
    rerank = json.loads(investigation.get("rerank_json") or "[]")
    version_id = next((row.get("workaround_version_id", "") for row in rerank
                       if row.get("key") == candidate), "")
    note = item.get("suggested_workaround", "").strip()[:4000]
    digest = hashlib.sha256(f"{vote}|{candidate}|{version_id}|{note}".encode()).hexdigest()
    receipt_key = f"jira_feedback:{item['key']}"
    if storage.get_state(receipt_key) == digest:
        return False
    actor = f"jira_field_{hashlib.sha256(f'{vote}|{candidate}'.encode()).hexdigest()[:16]}"
    feedback_id, created = storage.add_feedback(
        item["key"], candidate, vote, note, actor, investigation["id"],
        investigation["query_step"], investigation["query_error"], version_id)
    if not created:
        storage.update_feedback_note(feedback_id, note, actor)
    storage.set_state(receipt_key, digest)
    return True


INGEST_RUN_STATE = "ingest_run"


def _record_run(**values) -> None:
    try:
        previous = json.loads(storage.get_state(INGEST_RUN_STATE) or "{}")
    except ValueError:
        previous = {}
    storage.set_state(INGEST_RUN_STATE, json.dumps({**previous, **values}, sort_keys=True))


def ingest_once(actor: str = "worker", full: bool = False) -> dict:
    lease = HeldLease("jira_ingest")
    if not lease.acquire():
        _record_run(waiting_since=storage.utc_now(), waiting_actor=actor)
        return {"ok": False, "busy": True, "lease": lease_state("jira_ingest")}
    started = storage.utc_now()
    _record_run(state="running", started_at=started, finished_at="", error_type="", actor=actor,
                full_rebuild=full, waiting_since="", waiting_actor="")
    try:
        storage.audit(actor, "ingest_started", "jira", {"full_rebuild": full})
        with lease.fenced():
            result = _jira().ingest(lease.alive, actor, full)
        _record_run(state="completed", finished_at=storage.utc_now(),
                    fetched=result.get("fetched", 0), changed=result.get("changed_documents", 0))
        return result
    except BaseException as exc:
        # SystemExit from a graceful worker stop is recorded too, then re-raised.
        _record_run(state="failed", finished_at=storage.utc_now(), error_type=type(exc).__name__)
        storage.audit(actor, "ingest_failed", "jira", {"error_type": type(exc).__name__})
        raise
    finally:
        lease.release()


def refresh_tickets(keys: list[str], *, dry_run: bool = True, actor: str = "operator") -> dict:
    """Allowlisted refresh under the same ingestion lease; never prunes or resets.

    A dry run takes no lease and opens the database read-only: it reads Jira and the
    stored records and writes nothing (any attempted write fails).
    """
    if dry_run:
        with storage.read_only():
            return {"ok": True, **_jira().refresh_issues(keys, dry_run=True, actor=actor)}
    lease = HeldLease("jira_ingest")
    if not lease.acquire():
        return {"ok": False, "busy": True, "lease": lease_state("jira_ingest")}
    try:
        with lease.fenced():
            return {"ok": True, **_jira().refresh_issues(keys, dry_run=False, heartbeat=lease.alive, actor=actor)}
    finally:
        lease.release()


def ingestion_state() -> dict:
    """Operator view: running, waiting for lease, stale/recoverable, failed or completed."""
    try:
        run = json.loads(storage.get_state(INGEST_RUN_STATE) or "{}")
    except ValueError:
        run = {}
    lease = lease_state("jira_ingest")
    state = run.get("state") or "idle"
    if lease["state"] in {"running", "stale_recoverable"}:
        state = lease["state"]
        if run.get("waiting_since"):
            state = "waiting_for_lease" if lease["state"] == "running" else state
    elif state == "running":
        # The recorded run never finished and its lease is gone: the process ended abruptly.
        state = "failed"
        run = {**run, "error_type": run.get("error_type") or "ProcessEnded"}
    return {"state": state, "lease": lease, "last_run": run}


def clear_and_reingest(actor: str) -> dict:
    """Clear stored Jira history and rebuild it from the saved history JQL, under one lease."""
    holder = uuid.uuid4().hex
    if not storage.claim_lease("jira_ingest", holder, 7200):
        return {"ok": False, "busy": True}
    try:
        jira = _jira()
        check = jira.test_jql(jira_ingest_jql())
        if not check.get("sample_keys"):
            raise ValueError("The saved history JQL returned no Jira tickets, so nothing was cleared. "
                             "Fix the history JQL first.")
        storage.audit(actor, "ingest_started", "jira", {"full_rebuild": True, "cleared": True})
        from .history import HistoryIndex
        removed = storage.clear_jira_history(actor)
        HistoryIndex().reset()
        result = jira.ingest(lambda: storage.claim_lease("jira_ingest", holder, 7200), actor, True)
        return {**result, "cleared_documents": removed}
    except ValueError:
        raise
    except Exception as exc:
        storage.audit(actor, "ingest_failed", "jira", {"error_type": type(exc).__name__, "cleared": True})
        raise
    finally:
        storage.release_lease("jira_ingest", holder)


def jira_ingest_jql() -> str:
    from .config import config_value
    jql = config_value("JIRA_INGEST_JQL")
    if not jql:
        raise ValueError("Save a history JQL before clearing and re-ingesting.")
    return jql


def scan_once(actor: str = "worker", limit: int = 0) -> dict:
    lease = HeldLease("jira_scan", max_stall=900)
    if not lease.acquire():
        return {"ok": False, "busy": True}
    counts = {"scanned": 0, "skipped": 0, "feedback_harvested": 0, "published": 0, "queued": 0,
              "preview": 0, "unchanged": 0, "failed": 0}
    try:
        settings = storage.settings()
        corpus_version = storage.get_state("corpus_version")
        for item in _jira().inflow_issues(limit):
            if not lease.alive():
                raise RuntimeError("Jira scan lease was lost")
            key, updated = item["key"], item["updated"]
            try:
                counts["feedback_harvested"] += int(_harvest_jira_feedback(item))
            except Exception as exc:
                storage.audit(actor, "jira_feedback_harvest_failed", key,
                              {"error_type": type(exc).__name__})
            context = json.dumps({"settings": settings, "corpus_version": corpus_version,
                                  "pipeline_version": PIPELINE_VERSION,
                                  "source_policy_version": SOURCE_POLICY_VERSION,
                                  "connection_version": storage.get_state("connection_version"),
                                  "negative_feedback": storage.newest_negative_feedback(key)},
                                 sort_keys=True)
            context_hash = hashlib.sha256(context.encode()).hexdigest()
            previous = storage.scan_record(key)
            if (previous and previous["issue_updated"] == updated
                and previous["context_hash"] == context_hash):
                counts["skipped"] += 1
                continue
            counts["scanned"] += 1
            try:
                from . import progressive_reviews
                progressive_reviews.submit(key, actor, publish=True, issue_updated=updated,
                                           scan_context_hash=context_hash)
                counts["queued"] += 1
            except Exception as exc:
                counts["failed"] += 1
                storage.audit(actor, "scan_issue_failed", key,
                              {"error_type": type(exc).__name__})
        storage.audit(actor, "scan_completed", "jira", counts)
        return {"ok": counts["failed"] == 0, **counts}
    finally:
        lease.release()
