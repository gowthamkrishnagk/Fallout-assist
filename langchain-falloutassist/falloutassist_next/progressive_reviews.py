"""Durable, bounded FalloutAssist reviews for dashboard searches and scans."""
from __future__ import annotations

import hashlib
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

from . import storage

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fa-review")
_lock = threading.Lock()
_running = False
_DISPATCH_LEASE = "progressive_review_dispatch"


def submit(issue_key: str, actor: str, *, publish: bool = False,
           issue_updated: str = "", scan_context_hash: str = "") -> dict:
    from .plugins import ISSUE_KEY
    key = str(issue_key or "").strip().upper()
    if not ISSUE_KEY.fullmatch(key):
        raise ValueError("Enter a valid Jira ticket key.")
    job = storage.create_progressive_review(key, issue_updated, actor, publish, scan_context_hash)
    dispatch()
    return public_job(job["id"])


def public_job(job_id: str) -> dict | None:
    job = storage.progressive_review(job_id)
    if not job:
        return None
    result = {name: job[name] for name in ("id", "issue_key", "status", "comment_status", "created_at", "updated_at")}
    result["publish_requested"] = bool(job["publish_requested"])
    result["review_status"] = job["local_status"]
    result["result"] = {key: value for key, value in (job.get("local") or {}).items()
                        if key not in {"issue_context_hash", "issue_updated"}}
    return result


def dispatch() -> None:
    global _running
    with _lock:
        if _running or not storage.pending_progressive_reviews():
            return
        holder = uuid.uuid4().hex
        if not storage.claim_lease(_DISPATCH_LEASE, holder, 90):
            return
        _running = True
        try:
            _executor.submit(_dispatch_one, holder)
        except BaseException:
            _running = False
            storage.release_lease(_DISPATCH_LEASE, holder)
            raise


def _dispatch_one(holder: str) -> None:
    global _running
    stop, lost = threading.Event(), threading.Event()
    def heartbeat() -> None:
        while not stop.wait(25):
            try:
                if not storage.claim_lease(_DISPATCH_LEASE, holder, 90):
                    lost.set()
                    return
            except Exception:
                lost.set()
                return
    thread = threading.Thread(target=heartbeat, name="fa-review-lease", daemon=True)
    thread.start()
    try:
        storage.recover_progressive_reviews()
        _run_queue(lost)
    finally:
        stop.set()
        thread.join(timeout=1)
        try:
            storage.release_lease(_DISPATCH_LEASE, holder)
        finally:
            with _lock:
                _running = False
            dispatch()


def _run_queue(lost: threading.Event) -> None:
    while not lost.is_set():
        jobs = storage.pending_progressive_reviews()
        if not jobs:
            return
        _run(jobs[0])


def _update_scan_record(job: dict, result: dict) -> None:
    if not job.get("scan_context_hash") or not result.get("issue_context_hash"):
        return
    from .plugins import registry
    _, current = registry.get("jira").issue(job["issue_key"])
    fingerprint = hashlib.sha256((current.get("query_text") or "").encode()).hexdigest()
    if fingerprint == result["issue_context_hash"]:
        storage.save_scan_record(job["issue_key"], current.get("updated", ""), job["scan_context_hash"],
                                 result.get("status", "preview"))


def _run(job_id: str) -> None:
    from .workflow import investigate
    job = storage.progressive_review(job_id)
    if not job or job["status"] not in {"queued", "running"}:
        return
    storage.update_progressive_review(job_id, status="running", rovo_status="skipped", rovo_json="{}")
    try:
        # Retain a completed result after a restart; never repeat a finished publication.
        result = job.get("local") or {}
        retired = "Rovo agent suggestion" in str(result.get("comment_body") or "")
        if job["local_status"] != "completed" or retired:
            storage.update_progressive_review(job_id, local_status="running")
            result = investigate(job["issue_key"], job["actor"], publish=bool(job["publish_requested"]),
                                 recheck_publish_settings=True)
            result = {key: result.get(key) for key in ("investigation_id", "issue_key", "tier", "reasons",
                "status", "comment_id", "comment_body", "source_keys", "source_details", "retrieval_route",
                "review_required", "draft", "issue_updated", "issue_context_hash", "context_summary", "related_open_tickets",
                "assessment", "procedure", "latency_ms")}
            storage.update_progressive_review(job_id, local_status="completed", local_json=json.dumps(result))
        # A scan may have joined the dashboard job while it was running.
        job = storage.progressive_review(job_id)
        comment_status = ("published" if result.get("status") in {"published", "unchanged"} else
                          "failed" if result.get("status") == "publish_failed" else "not_requested")
        # A deferred review leaves no scan record, so the next scan reviews the ticket again.
        if result.get("investigation_id") and comment_status != "failed" and result.get("status") != "deferred":
            try:
                _update_scan_record(job, result)
            except Exception as exc:
                storage.audit(job["actor"], "review_scan_state_deferred", job["issue_key"],
                              {"job_id": job_id, "error_type": type(exc).__name__})
        storage.update_progressive_review(job_id, status="failed" if comment_status == "failed" else "completed",
                                          comment_status=comment_status)
        storage.audit(job["actor"], "review_completed", job["issue_key"],
                      {"job_id": job_id, "comment_status": comment_status})
    except Exception as exc:
        storage.update_progressive_review(job_id, status="failed", local_status="unavailable",
            comment_status="failed", local_json=json.dumps({"status": "unavailable",
            "message": "FalloutAssist could not complete the review. Retry or investigate manually."}))
        storage.audit(job["actor"], "review_failed", job["issue_key"],
                      {"job_id": job_id, "error_type": type(exc).__name__})
