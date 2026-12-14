"""Queued, read-only FalloutAssist knowledge packages for downstream applications."""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from . import storage

_lock = threading.RLock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fa-knowledge-job")
_running_job = ""
QUEUE_KEY = "falloutassist:knowledge_queue"
JOB_PREFIX = "falloutassist:knowledge_job:"
# Read-only compatibility for jobs submitted before the independent agent was retired.
_LEGACY_QUEUE_KEY = "rovo_a2a:knowledge_queue"
_LEGACY_JOB_PREFIX = "rovo_a2a:knowledge_job:"
MAX_QUEUED_JOBS = 10


class _KnowledgeState(TypedDict, total=False):
    job_id: str
    issue_key: str
    actor: str
    created_at: str
    started_at: str
    job_started: float
    falloutassist: dict
    package: dict


def _job(job_id: str) -> dict | None:
    return storage.integration_secret(JOB_PREFIX + job_id) or storage.integration_secret(_LEGACY_JOB_PREFIX + job_id)


def get_job(job_id: str) -> dict | None:
    value = _job(job_id)
    if not value:
        return None
    response = {key: value.get(key) for key in
                ("job_id", "issue_key", "status", "created_at", "updated_at", "progress", "result", "error")}
    response["progress"] = {"falloutassist": (response.get("progress") or {}).get("falloutassist", value["status"])}
    if response.get("result"):
        package = json.loads(json.dumps(response["result"]))
        proposal = (package.get("proposals") or {}).get("falloutassist", {})
        package["proposals"] = {"falloutassist": proposal}
        package["schema_version"] = "2.0"
        package["status"] = "ready" if proposal.get("status") == "completed" else "failed"
        response.update(result=package, status=package["status"])
    return response


def submit(issue_key: str, actor: str) -> dict:
    """Persist work and return immediately; identical active ticket jobs are reused."""
    from .plugins import ISSUE_KEY
    issue_key = issue_key.strip().upper()
    if not ISSUE_KEY.fullmatch(issue_key):
        raise ValueError("Enter a valid Jira ticket key.")
    with _lock:
        queue = storage.integration_secret(QUEUE_KEY) or {"job_ids": []}
        for job_id in queue.get("job_ids", []):
            item = _job(job_id)
            if item and item.get("issue_key") == issue_key and item.get("status") in {"queued", "running"}:
                return {"job_id": job_id, "issue_key": issue_key, "status": item["status"], "deduplicated": True}
        if len(queue.get("job_ids", [])) >= MAX_QUEUED_JOBS:
            raise RuntimeError("The FalloutAssist knowledge queue is full. Retry shortly.")
        job_id, now = uuid.uuid4().hex, storage.utc_now()
        storage.save_integration_secret(JOB_PREFIX + job_id, {
            "job_id": job_id, "issue_key": issue_key, "actor": actor,
            "status": "queued", "created_at": now, "updated_at": now})
        queue.setdefault("job_ids", []).append(job_id)
        storage.save_integration_secret(QUEUE_KEY, queue)
        _dispatch_locked()
        return {"job_id": job_id, "issue_key": issue_key, "status": "queued", "deduplicated": False}


def _dispatch_locked() -> None:
    global _running_job
    if _running_job:
        return
    job_ids = (storage.integration_secret(QUEUE_KEY) or {}).get("job_ids", [])
    if job_ids:
        _running_job = job_ids[0]
        future = _executor.submit(_run, _running_job)
        future.add_done_callback(lambda completed, current=_running_job: _handle_unexpected(current, completed))


def _handle_unexpected(job_id: str, future) -> None:
    error = future.exception()
    if error is None:
        return
    item = _job(job_id)
    if item:
        item.update(status="failed", error=type(error).__name__, updated_at=storage.utc_now())
        storage.save_integration_secret(JOB_PREFIX + job_id, item)
    _finish_queue(job_id)


def _falloutassist_node(state: _KnowledgeState) -> dict:
    from .workflow import investigate
    started = time.monotonic()
    try:
        result = {"status": "completed", "result": investigate(state["issue_key"], state["actor"], False)}
    except Exception as exc:
        result = {"status": "unavailable", "error": type(exc).__name__}
    result["elapsed_ms"] = round((time.monotonic() - started) * 1000)
    return {"falloutassist": result}


def _assemble_node(state: _KnowledgeState) -> dict:
    branch = state["falloutassist"]
    result = branch.get("result") or {}
    package = {
        "schema_version": "2.0", "package_id": state["job_id"], "generated_at": storage.utc_now(),
        "total_elapsed_ms": round((time.monotonic() - state["job_started"]) * 1000),
        "queue_wait_ms": max(0, round((datetime.fromisoformat(state["started_at"]) -
                                       datetime.fromisoformat(state["created_at"])).total_seconds() * 1000)),
        "issue": {"key": state["issue_key"]},
        "status": "ready" if branch["status"] == "completed" else "failed",
        "context_summary": result.get("context_summary", {}),
        "proposals": {"falloutassist": {
            "status": branch["status"], "confidence": result.get("tier", ""),
            "reasoning": result.get("reasons", []),
            "review_required": result.get("review_required", result.get("tier") != "high"),
            "retrieval_route": result.get("retrieval_route", []),
            "source_details": result.get("source_details", []),
            "final_suggestion": result.get("draft") or (result.get("supervisor_result") or {}).get("draft", {}),
            "local_retrieval_suggestion": (result.get("branch_drafts") or {}).get("local", {}),
            "rovo_search_suggestion": (result.get("branch_drafts") or {}).get("rovo", {}),
            "source_keys": result.get("source_keys", []), "branch_agreement": result.get("branch_agreement", ""),
            # Similarity, evidence strength, applicability, validation and review requirement.
            "assessment": result.get("assessment", {}),
            "procedure": result.get("procedure", {}),
            "investigation_id": result.get("investigation_id", ""), "elapsed_ms": branch["elapsed_ms"],
            **({"error": branch["error"]} if branch.get("error") else {})}},
        "execution_guidance": {"may_execute": False,
            "required_checks": ["verify current order and identifiers", "check proposal prerequisites",
                                "confirm destructive actions before execution"],
            "note": "Historical guidance requires applicability checks and authorised action tools."}}
    return {"package": package}


def _build_graph():
    graph = StateGraph(_KnowledgeState)
    graph.add_node("falloutassist", _falloutassist_node)
    graph.add_node("assemble", _assemble_node)
    graph.add_edge(START, "falloutassist")
    graph.add_edge("falloutassist", "assemble")
    graph.add_edge("assemble", END)
    return graph.compile()


KNOWLEDGE_GRAPH = _build_graph()


def _run(job_id: str) -> None:
    item = _job(job_id)
    if not item:
        _finish_queue(job_id)
        return
    started_at, started = storage.utc_now(), time.monotonic()
    item.update(status="running", updated_at=started_at, progress={"falloutassist": "running"})
    storage.save_integration_secret(JOB_PREFIX + job_id, item)
    state = KNOWLEDGE_GRAPH.invoke({"job_id": job_id, "issue_key": item["issue_key"], "actor": item["actor"],
        "started_at": started_at, "created_at": item["created_at"], "job_started": started})
    item.update(status=state["package"]["status"], result=state["package"],
                progress={"falloutassist": state["falloutassist"]["status"]}, updated_at=storage.utc_now())
    storage.save_integration_secret(JOB_PREFIX + job_id, item)
    storage.audit(item["actor"], "knowledge_package_completed", item["issue_key"],
                  {"job_id": job_id, "status": item["status"], "elapsed_ms": state["falloutassist"]["elapsed_ms"]})
    _finish_queue(job_id)


def _finish_queue(job_id: str) -> None:
    global _running_job
    with _lock:
        queue = storage.integration_secret(QUEUE_KEY) or {"job_ids": []}
        queue["job_ids"] = [value for value in queue.get("job_ids", []) if value != job_id]
        storage.save_integration_secret(QUEUE_KEY, queue)
        if _running_job == job_id:
            _running_job = ""
        _dispatch_locked()


def resume_pending() -> None:
    """Resume queued jobs; old requests resume only the FalloutAssist workflow."""
    global _running_job
    with _lock:
        _running_job = ""
        queue = storage.integration_secret(QUEUE_KEY)
        if queue is None:
            queue = storage.integration_secret(_LEGACY_QUEUE_KEY) or {"job_ids": []}
        valid = []
        for job_id in queue.get("job_ids", []):
            item = _job(job_id)
            if item and item.get("status") not in {"ready", "partial", "failed"}:
                item.update(status="queued", updated_at=storage.utc_now())
                storage.save_integration_secret(JOB_PREFIX + job_id, item)
                valid.append(job_id)
        storage.save_integration_secret(QUEUE_KEY, {"job_ids": valid})
        _dispatch_locked()
