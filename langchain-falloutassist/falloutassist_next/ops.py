"""Read-only operations views: monitoring summary, alerts, traces and evaluations.

Everything here is derived from data the app already keeps (investigations and
their ``retrieval_route`` events, the audit log, feedback, settings, leases,
evaluation reports written by ``evaluate_retrieval.py`` and the Synapt sync
state file). Nothing is invented: a value that cannot be derived is ``None``
and the dashboard shows it as "not available".
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic

from . import storage
from .config import DATA_DIR, config_value
from .redact import scrub

FAILED = {"timeout", "unavailable", "error"}
# Route stages that represent calls to a retrieval source, keyed by source.
SOURCES = {
    "local": {"label": "Local search", "stages": ("local_search",),
              "budget_setting": "local_retrieval_timeout_seconds"},
    "rovo_mcp": {"label": "Rovo MCP", "stages": ("rovo_mcp",),
                 "budget_setting": "rovo_retrieval_budget_seconds"},
    "synapt": {"label": "Synapt", "stages": ("synapt",),
               "budget_setting": "synapt_retrieval_budget_seconds"},
    "rerank": {"label": "AI rerank", "stages": ("local_reranker", "combined_reranker", "synapt_reranker"),
               "budget_setting": "routing_rerank_timeout_seconds"},
}
PUBLISH_ACTIONS = ("jira_published", "jira_comment_unchanged", "jira_publish_failed",
                   "jira_publication_needs_reconciliation", "jira_publish_skipped_low_confidence")
FAILURE_ACTIONS = ("scan_issue_failed", "ingest_failed", "llm_rerank_failed", "specialist_failed",
                   "jira_draft_failed", "jira_feedback_harvest_failed", "jira_publish_failed",
                   "jira_publication_needs_reconciliation", "supervisor_synthesis_failed",
                   "workaround_synthesis_failed", "document_index_failed",
                   "semantic_cache_remote_clear_failed", "document_vector_cleanup_failed")
# Alert thresholds, also returned to the dashboard so operators can see them.
THRESHOLDS = {"source_down_failure_rate": 0.5, "source_degraded_failure_rate": 0.1,
              "source_timeout_rate": 0.2, "min_runs": 3, "review_rate_high": 0.5,
              "review_rate_rise": 0.15, "min_investigations": 5,
              "synapt_sync_stale_minutes": 150, "negative_feedback_share": 0.5,
              "min_feedback": 3}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(len(ordered) * fraction) - 1)], 1)


def _settings(row: dict) -> dict:
    if "_settings" in row:
        return row["_settings"]
    try:
        value = json.loads(row.get("settings_json") or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _slim(row: dict) -> dict:
    """A run with only what the overview reads. Its saved prompts are most of its size, and
    each figure would otherwise parse them again."""
    settings = _settings(row)
    kept = {key: settings[key] for key in ("retrieval_route", "review_required", "reranker_trace_id",
                                           "langfuse_enabled") if key in settings}
    kept["source_details"] = [{"origins": item.get("origins")} for item in settings.get("source_details") or []
                              if isinstance(item, dict)]
    kept["llm_calls"] = [{key: call.get(key) for key in ("stage", "status", "elapsed_ms", "usage") if key in call}
                         for call in settings.get("llm_calls") or [] if isinstance(call, dict)]
    return {**{key: value for key, value in row.items() if key != "settings_json"}, "_settings": kept}


def investigation_row(row: dict) -> dict:
    """Compact, list-friendly view of one stored investigation."""
    settings = _settings(row)
    route = [event for event in settings.get("retrieval_route") or [] if isinstance(event, dict)]
    details = settings.get("source_details") or []
    origins = sorted({origin for item in details if isinstance(item, dict)
                      for origin in (item.get("origins") or [])})
    try:
        source_keys = json.loads(row.get("source_keys_json") or "[]")
    except ValueError:
        source_keys = []
    elapsed = [event.get("elapsed_ms") for event in route
               if isinstance(event.get("elapsed_ms"), (int, float))]
    return {"id": row["id"], "issue_key": row["issue_key"], "created_at": row["created_at"],
            "tier": row["tier"], "status": row["status"],
            "review_required": bool(settings.get("review_required", row["tier"] == "low")),
            "source_count": len(source_keys), "origins": origins,
            "route": [{key: event.get(key) for key in ("stage", "status", "elapsed_ms", "candidate_count")}
                      for event in route],
            "failed_stages": [event.get("stage") for event in route if event.get("status") in FAILED],
            "route_elapsed_ms": sum(elapsed) if elapsed else None,
            "query_step": row.get("query_step", ""), "query_error": row.get("query_error", ""),
            "trace_id": row.get("trace_id"),
            "reranker_trace_id": settings.get("reranker_trace_id"),
            "langfuse_enabled": bool(settings.get("langfuse_enabled"))}


def investigation_rows(limit: int = 100, tier: str = "", status: str = "",
                       review: str = "", issue: str = "", failed_only: bool = False) -> list[dict]:
    rows = [investigation_row(row) for row in storage.latest_investigations(min(limit * 5, 2000))]
    issue = issue.strip().upper()
    result = [row for row in rows
              if (not tier or row["tier"] == tier) and (not status or row["status"] == status)
              and (not review or row["review_required"] == (review == "yes"))
              and (not issue or issue in row["issue_key"].upper())
              and (not failed_only or row["failed_stages"])]
    return result[:limit]


def _source_health(rows: list[dict], settings: dict) -> dict:
    stats = {}
    for name, spec in SOURCES.items():
        events = []
        for row in rows:  # rows are newest first
            for event in _settings(row).get("retrieval_route") or []:
                if isinstance(event, dict) and event.get("stage") in spec["stages"]:
                    events.append((row["created_at"], event))
        counts = Counter(str(event.get("status", "unknown")) for _, event in events)
        attempted = [(at, event) for at, event in events if event.get("status") != "skipped"]
        failures = sum(counts[status] for status in FAILED)
        latencies = [float(event["elapsed_ms"]) for _, event in attempted
                     if isinstance(event.get("elapsed_ms"), (int, float))]
        rate = failures / len(attempted) if attempted else None
        timeout_rate = counts["timeout"] / len(attempted) if attempted else None
        recent = [event.get("status") for _, event in attempted[:THRESHOLDS["min_runs"]]]
        if name == "synapt" and (settings.get("synapt_mode") == "off" or not _synapt_configured()):
            state = "disabled"
        elif not attempted:
            state = "idle"
        elif (len(recent) >= THRESHOLDS["min_runs"] and all(status in FAILED for status in recent)) or (
                len(attempted) >= THRESHOLDS["min_runs"] and rate >= THRESHOLDS["source_down_failure_rate"]):
            state = "down"
        elif failures and rate >= THRESHOLDS["source_degraded_failure_rate"]:
            state = "degraded"
        else:
            state = "healthy"
        last_failure = next(((at, event) for at, event in events if event.get("status") in FAILED), None)
        stats[name] = {"label": spec["label"], "state": state, "runs": len(events),
                       "attempted": len(attempted), "statuses": dict(counts),
                       "failure_rate": None if rate is None else round(rate, 3),
                       "timeout_rate": None if timeout_rate is None else round(timeout_rate, 3),
                       "latency_ms": {"p50": _percentile(latencies, .5), "p95": _percentile(latencies, .95),
                                      "max": round(max(latencies), 1) if latencies else None},
                       "budget_setting": spec["budget_setting"],
                       "budget_seconds": settings.get(spec["budget_setting"]),
                       "last_status": attempted[0][1].get("status") if attempted else None,
                       "last_at": attempted[0][0] if attempted else None,
                       "last_failure": {"at": last_failure[0], "status": last_failure[1].get("status"),
                                        "reason": last_failure[1].get("reason", "")} if last_failure else None}
    return stats


def _buckets(rows: list[dict], feedback: list[dict], start: datetime, hours: int) -> list[dict]:
    step = timedelta(hours=1) if hours <= 48 else timedelta(days=1)
    origin = start.replace(minute=0, second=0, microsecond=0)
    if step.days:
        origin = origin.replace(hour=0)
    count = int(((_now() - origin) / step)) + 1
    buckets = [{"start": (origin + step * index).isoformat(), "total": 0, "high": 0, "medium": 0,
                "low": 0, "review": 0, "up": 0, "down": 0} for index in range(count)]
    def slot(value: str):
        at = _parse_time(value)
        if not at:
            return None
        index = int((at - origin) / step)
        return buckets[index] if 0 <= index < len(buckets) else None
    for row in rows:
        bucket = slot(row["created_at"])
        if bucket:
            bucket["total"] += 1
            bucket[row["tier"]] = bucket.get(row["tier"], 0) + 1
            bucket["review"] += int(investigation_row(row)["review_required"])
    for item in feedback:
        bucket = slot(item["created_at"])
        if bucket and item.get("vote") in ("up", "down"):
            bucket[item["vote"]] += 1
    return buckets


def _job(action: str, failure: str, interval: int, lease: str) -> dict:
    last = storage.latest_audit_event(action)
    failed = storage.latest_audit_event(failure) if failure else None
    last_at = _parse_time(last["created_at"]) if last else None
    age = round((_now() - last_at).total_seconds() / 60, 1) if last_at else None
    failed_after = bool(failed and (not last or failed["id"] > last["id"]))
    # A run is overdue when nothing completed within three intervals (minimum 15 minutes slack).
    overdue = bool(interval) and not storage.lease_active(lease) and (
        age is None or age > max(interval * 3, interval + 15))
    return {"interval_minutes": interval, "running": storage.lease_active(lease),
            "last_completed_at": last["created_at"] if last else None,
            "minutes_since_last": age, "last_result": last["data"] if last else None,
            "last_failure_at": failed["created_at"] if failed else None,
            "failed_since_last_success": failed_after, "overdue": overdue}


def _sync_error(key: str, value) -> bool:
    """An 'error*' field with content, or a status field that reads as a failure."""
    name = key.lower()
    if "error" in name:
        return value not in (None, "", False, 0, "0 item(s)")
    if name in {"status", "last_status", "result", "state"} and isinstance(value, str):
        return bool(re.search(r"error|fail", value, re.I))
    return False


def synapt_sync_status() -> dict:
    """Read the hourly Synapt sync state and log tail, if this host keeps them."""
    directory = Path(os.getenv("SYNAPT_SYNC_DIR", "") or DATA_DIR / "synapt_sync")
    state_path, log_path = directory / "sync_state.json", directory / "sync.log"
    result = {"available": state_path.exists() or log_path.exists(), "directory": str(directory),
              "state": None, "state_updated_at": None, "minutes_since_update": None,
              "log_updated_at": None, "log_error_lines": [], "log_tail": [], "error_indicated": False,
              "read_error": None}
    if state_path.exists():
        try:
            modified = datetime.fromtimestamp(state_path.stat().st_mtime, timezone.utc)
            result["state_updated_at"] = modified.isoformat()
            result["minutes_since_update"] = round((_now() - modified).total_seconds() / 60, 1)
            raw = json.loads(state_path.read_text("utf-8")[:1_000_000])
            state = {}
            for key, value in (raw.items() if isinstance(raw, dict) else []):
                if isinstance(value, (str, int, float, bool)) or value is None:
                    state[str(key)[:80]] = scrub(value)[:300] if isinstance(value, str) else value
                elif isinstance(value, (list, dict)):
                    state[str(key)[:80]] = f"{len(value)} item(s)"
            result["state"] = state
            result["error_indicated"] = any(_sync_error(key, value) for key, value in state.items())
        except (OSError, ValueError) as exc:
            result["read_error"] = f"sync_state.json could not be read ({type(exc).__name__})"
    if log_path.exists():
        try:
            modified = datetime.fromtimestamp(log_path.stat().st_mtime, timezone.utc)
            result["log_updated_at"] = modified.isoformat()
            with log_path.open("rb") as handle:
                handle.seek(max(0, log_path.stat().st_size - 65536))
                lines = handle.read().decode("utf-8", "replace").splitlines()[-200:]
            clean = [scrub(line)[:300] for line in lines if line.strip()]
            result["log_tail"] = clean[-12:]
            result["log_error_lines"] = [line for line in clean
                                         if re.search(r"\b(error|traceback|exception|failed)\b", line, re.I)][-10:]
        except OSError as exc:
            result["read_error"] = f"sync.log could not be read ({type(exc).__name__})"
    return result


def knowledge_writer_status() -> dict:
    """Outbox counts and the last run, or the error that prevented reading them."""
    try:
        from . import knowledge_writer
        return {"available": True, **knowledge_writer.status()}
    except Exception as exc:  # the view must render even if the tables are missing
        return {"available": False, "error": f"{type(exc).__name__}"}


def _hours_since(value: str) -> float | None:
    try:
        then = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    then = then if then.tzinfo else then.replace(tzinfo=timezone.utc)
    return round((_now() - then).total_seconds() / 3600, 1)


def _synapt_configured() -> bool:
    from . import synapt
    return synapt.configured()


def _model_usage(rows: list[dict], chats: list[dict]) -> dict:
    """Model calls, errors, time and tokens per stage from the runs' saved prompt logs."""
    stages: dict[str, dict] = defaultdict(lambda: {"calls": 0, "errors": 0, "not_called": 0, "times": [],
                                                   "input_tokens": 0, "output_tokens": 0})
    reported = False
    for row in rows:
        for call in _settings(row).get("llm_calls") or []:
            stage = stages[str(call.get("stage", "unknown"))]
            if call.get("status") == "not_called":
                stage["not_called"] += 1
                continue
            stage["calls"] += 1
            stage["errors"] += int(call.get("status") not in ("ok", "running"))
            if isinstance(call.get("elapsed_ms"), (int, float)):
                stage["times"].append(float(call["elapsed_ms"]))
            tokens = (call.get("usage") or {}).get("tokens") or {}
            reported = reported or bool((call.get("usage") or {}).get("tokens_reported"))
            stage["input_tokens"] += int(tokens.get("input") or 0)
            stage["output_tokens"] += int(tokens.get("output") or 0)
    chat_tokens = {"input": 0, "output": 0}
    for event in chats:
        for key in chat_tokens:
            chat_tokens[key] += int(((event["data"].get("usage") or {}).get("tokens") or {}).get(key) or 0)
    reported = reported or any(chat_tokens.values())
    return {"stages": {name: {"calls": s["calls"], "errors": s["errors"], "cache_hits": s["not_called"],
                              "p50_ms": _percentile(s["times"], .5), "p95_ms": _percentile(s["times"], .95),
                              "input_tokens": s["input_tokens"], "output_tokens": s["output_tokens"]}
                       for name, s in sorted(stages.items())},
            "chat": {"answers": len(chats), "input_tokens": chat_tokens["input"],
                     "output_tokens": chat_tokens["output"]},
            "tokens_reported": reported,
            "note": "From prompt logs saved with each run; runs before prompt logging have none. "
                    "Cost is not shown because model prices are not configured."}


# 30 and 90 days read thousands of runs, so those answers are kept and renewed in the background.
LONG_WINDOW_HOURS, LONG_WINDOW_SECONDS = 168, 600
_kept: dict[int, tuple[float, dict]] = {}
_renewing: set[int] = set()
_kept_lock = threading.Lock()


def live_overview(hours: int = 24) -> dict:
    """The overview for the dashboard. Up to 7 days is always computed now; a longer window
    answers at once from the last result, with its live parts brought up to date."""
    if hours <= LONG_WINDOW_HOURS:
        return overview(hours)
    kept = _kept.get(hours)
    if kept is None:
        return _renew(hours)
    if monotonic() - kept[0] > LONG_WINDOW_SECONDS:
        with _kept_lock:
            start = hours not in _renewing
            _renewing.add(hours)
        if start:
            threading.Thread(target=_renew, args=(hours,), name="ops-overview", daemon=True).start()
    result, settings = kept[1], storage.settings()
    live = bool(settings["publish_enabled"] and not settings["dry_run"])
    return {**result, "synapt": {**result["synapt"], "writer": knowledge_writer_status()},
            "publishing": {**result["publishing"], "mode": "live" if live else "dry_run",
                           "publish_enabled": settings["publish_enabled"], "dry_run": settings["dry_run"]}}


def prepare_long_windows() -> threading.Thread:
    """Compute 30 and 90 days after a start, so nobody waits for the first one."""
    def work() -> None:
        for hours in (720, 2160):
            try:
                _renew(hours)
            except Exception as exc:      # the page computes it on request instead
                print(f"Preparing the {hours} h overview failed: {type(exc).__name__}", flush=True)
    thread = threading.Thread(target=work, name="ops-overview-start", daemon=True)
    thread.start()
    return thread


def _renew(hours: int) -> dict:
    try:
        result = overview(hours)
        _kept[hours] = (monotonic(), result)
        return result
    finally:
        with _kept_lock:
            _renewing.discard(hours)


def overview(hours: int = 24) -> dict:
    now = _now()
    start = now - timedelta(hours=hours)
    previous_start = start - timedelta(hours=hours)
    rows, previous = [], []
    for row in storage.investigations_since(previous_start.isoformat()):
        (previous if (_parse_time(row["created_at"]) or now) < start else rows).append(_slim(row))
    feedback = storage.feedback_since(start.isoformat())
    settings = storage.settings()
    compact = [investigation_row(row) for row in rows]
    review = sum(row["review_required"] for row in compact)
    previous_review = sum(investigation_row(row)["review_required"] for row in previous)
    by_action = storage.audit_counts_since(start.isoformat(), PUBLISH_ACTIONS + FAILURE_ACTIONS)
    publish_live = bool(settings["publish_enabled"] and not settings["dry_run"])
    stage_latency = defaultdict(list)
    for row in rows:
        for event in _settings(row).get("retrieval_route") or []:
            if (isinstance(event, dict) and isinstance(event.get("elapsed_ms"), (int, float))
                    and event.get("status") != "skipped"):
                stage_latency[str(event.get("stage"))].append(float(event["elapsed_ms"]))
    route_totals = [row["route_elapsed_ms"] for row in compact if row["route_elapsed_ms"] is not None]
    langfuse_base = config_value("LANGFUSE_BASE_URL")
    result = {
        "generated_at": now.isoformat(), "window_hours": hours, "window_start": start.isoformat(),
        "thresholds": THRESHOLDS,
        "investigations": {
            "total": len(rows), "previous_total": len(previous),
            "tiers": {tier: sum(1 for row in rows if row["tier"] == tier) for tier in ("high", "medium", "low")},
            "statuses": dict(Counter(row["status"] for row in rows)),
            "review_required": review,
            "review_rate": round(review / len(rows), 3) if rows else None,
            "previous_review_rate": round(previous_review / len(previous), 3) if previous else None,
            "with_failed_stage": sum(1 for row in compact if row["failed_stages"]),
        },
        "publishing": {"mode": "live" if publish_live else "dry_run",
                       "publish_enabled": settings["publish_enabled"], "dry_run": settings["dry_run"],
                       "events": {action: by_action.get(action, 0) for action in PUBLISH_ACTIONS},
                       "recent_failures": [{"at": event["created_at"], "issue_key": event["subject"],
                                            "action": event["action"],
                                            "reason": event["data"].get("reason") or event["data"].get("error_type", "")}
                                           for event in storage.latest_audit_events(start.isoformat(), (
                                               "jira_publish_failed", "jira_publication_needs_reconciliation"), 10)]},
        "sources": _source_health(rows, settings),
        "latency": {"route_total_ms": {"p50": _percentile(route_totals, .5), "p95": _percentile(route_totals, .95),
                                       "samples": len(route_totals)},
                    "stages": {stage: {"p50": _percentile(values, .5), "p95": _percentile(values, .95),
                                       "max": round(max(values), 1), "samples": len(values)}
                               for stage, values in sorted(stage_latency.items())},
                    "note": "Sum of recorded route-stage times; ticket load, drafting and publishing are not timed."},
        "failures": {action: by_action.get(action, 0) for action in FAILURE_ACTIONS if by_action.get(action)},
        "recent_failures": [{"at": event["created_at"], "action": event["action"], "subject": event["subject"],
                             "error_type": event["data"].get("error_type") or event["data"].get("reason", "")}
                            for event in storage.latest_audit_events(start.isoformat(), FAILURE_ACTIONS, 15)],
        "feedback": {"up": sum(1 for item in feedback if item["vote"] == "up"),
                     "down": sum(1 for item in feedback if item["vote"] == "down")},
        "jobs": {"scan": _job("scan_completed", "", settings["scan_interval_minutes"], "jira_scan"),
                 "ingest": _job("ingest_completed", "ingest_failed", settings["ingest_interval_minutes"], "jira_ingest")},
        "synapt": {"mode": settings["synapt_mode"], "enabled": settings["synapt_mode"] != "off",
                   "configured": _synapt_configured(),
                   "budget_seconds": settings["synapt_retrieval_budget_seconds"],
                   "sync": synapt_sync_status(),
                   "writer": knowledge_writer_status()},
        "tracing": {"langfuse_enabled": settings["langfuse_enabled"],
                    "langfuse_base_url": langfuse_base or None},
        "timeline": _buckets(rows, feedback, start, hours),
    }
    result["model_usage"] = _model_usage(rows, storage.audit_since(start.isoformat(), ("chat_answered",)))
    result["alerts"] = alerts(result)
    return result


def _counts(statuses: dict) -> str:
    return ", ".join(f"{count} {status.replace('_', ' ')}" for status, count in
                     sorted(statuses.items(), key=lambda item: -item[1]))


def alerts(view: dict) -> list[dict]:
    """Actionable conditions derived from an overview; most severe first."""
    found = []

    def add(severity, key, title, detail, action, section):
        found.append({"severity": severity, "id": key, "title": title, "detail": detail,
                      "action": action, "section": section})

    for name, source in view["sources"].items():
        label, budget = source["label"], source["budget_setting"]
        if source["state"] == "down":
            add("critical", f"source_down:{name}", f"{label} is failing",
                f"{_counts(source['statuses'])} in the last {view['window_hours']} h; failure rate "
                f"{round((source['failure_rate'] or 0) * 100)}%. Last failure: "
                f"{(source['last_failure'] or {}).get('reason', 'not recorded')}.",
                f"Check the {label} connection and credentials under Settings → Connections, then preview a ticket.",
                "monitoring")
        elif (source["timeout_rate"] or 0) >= THRESHOLDS["source_timeout_rate"] and source["attempted"] >= THRESHOLDS["min_runs"]:
            add("warning", f"source_timeout:{name}", f"{label} is timing out",
                f"{source['statuses'].get('timeout', 0)} of {source['attempted']} calls timed out "
                f"(p95 {source['latency_ms']['p95']} ms, budget {source['budget_seconds']} s).",
                f"Investigate {label} latency, or raise '{budget}' in Settings if the source is healthy but slow.",
                "monitoring")
        elif source["state"] == "degraded":
            add("warning", f"source_degraded:{name}", f"{label} is degraded",
                f"Failure rate {round((source['failure_rate'] or 0) * 100)}% over {source['attempted']} calls ({_counts(source['statuses'])}).",
                "Open recent investigations filtered to failed stages to see the reasons.", "investigations")
    inv = view["investigations"]
    rate, before = inv["review_rate"], inv["previous_review_rate"]
    if rate is not None and inv["total"] >= THRESHOLDS["min_investigations"]:
        if before is not None and inv["previous_total"] >= THRESHOLDS["min_investigations"] and rate - before >= THRESHOLDS["review_rate_rise"]:
            add("warning", "review_rate_rising", "Manual-review rate is rising",
                f"{round(rate * 100)}% of {inv['total']} investigations need review, up from {round(before * 100)}% in the previous window.",
                "Check source health and the quality-gate reasons on recent review-required investigations.", "investigations")
        elif rate >= THRESHOLDS["review_rate_high"]:
            add("warning", "review_rate_high", "Most investigations need manual review",
                f"{round(rate * 100)}% of {inv['total']} investigations in the last {view['window_hours']} h need review.",
                "Check source health and the quality-gate reasons on recent investigations.", "investigations")
    scan, ingest = view["jobs"]["scan"], view["jobs"]["ingest"]
    if scan["overdue"]:
        add("critical", "scan_not_running", "New-ticket scan is not running",
            (f"Last completed scan {scan['minutes_since_last']} min ago" if scan["last_completed_at"] else "No completed scan recorded")
            + f"; schedule is every {scan['interval_minutes']} min.",
            "Check that the worker service is running on the host (worker.py --loop) and review its log.", "monitoring")
    if ingest["failed_since_last_success"]:
        add("critical", "ingest_failed", "Jira history ingestion failed",
            f"Ingestion failed at {ingest['last_failure_at']} and has not completed since.",
            "Check the Jira connection and history JQL, then run Refresh past tickets from Knowledge.", "knowledge")
    elif ingest["overdue"]:
        add("warning", "ingest_overdue", "Jira history refresh is overdue",
            (f"Last completed ingestion {ingest['minutes_since_last']} min ago" if ingest["last_completed_at"] else "No completed ingestion recorded")
            + f"; schedule is every {ingest['interval_minutes']} min.",
            "Check that the worker service is running, or run a refresh from Knowledge.", "knowledge")
    events = view["publishing"]["events"]
    publish_errors = events["jira_publish_failed"] + events["jira_publication_needs_reconciliation"]
    if publish_errors:
        keys = ", ".join(dict.fromkeys(item["issue_key"] for item in view["publishing"]["recent_failures"]))
        add("critical", "publish_errors", "Jira comment publishing failed",
            f"{publish_errors} publish failure(s) in the last {view['window_hours']} h: {keys}.",
            "Check those tickets in Jira for a missing or duplicate comment, and the Jira credentials.", "investigations")
    failures = view["failures"]
    if failures.get("scan_issue_failed"):
        add("warning", "scan_issue_failed", "Some tickets failed during scans",
            f"{failures['scan_issue_failed']} ticket investigation(s) raised an error during scans.",
            "Open Activity log entries for scan_issue_failed to see the ticket keys and error types.", "audit")
    if failures.get("llm_rerank_failed"):
        add("warning", "rerank_failed", "AI relevance scoring failed",
            f"{failures['llm_rerank_failed']} rerank failure(s); fallback scores cannot authorize a route.",
            "Check the AI service connection and quota under Settings → Connections.", "monitoring")
    synapt = view["synapt"]
    sync = synapt["sync"]
    if synapt["mode"] in ("always", "only") and not synapt["configured"]:
        add("warning", "synapt_unconfigured", "Synapt is enabled without credentials",
            f"synapt_mode is '{synapt['mode']}' but the client ID, client secret or ticket provider ID is missing, so Synapt is skipped.",
            "Add the credentials to the host .env and the provider ID under Connections, or set Synapt mode to off in Settings.", "settings")
    if sync["available"]:
        if sync["read_error"] or sync["error_indicated"] or sync["log_error_lines"]:
            add("warning", "synapt_sync_errors", "Synapt sync reported errors",
                sync["read_error"] or (sync["log_error_lines"][-1] if sync["log_error_lines"] else "sync_state.json reports an error."),
                "Review the Synapt sync log on the host and re-run the export.", "monitoring")
        stale = sync["minutes_since_update"]
        if stale is not None and stale > THRESHOLDS["synapt_sync_stale_minutes"]:
            add("warning", "synapt_sync_stale", "Synapt hourly sync is stale",
                f"sync_state.json was last updated {stale} min ago.",
                "Check the hourly sync timer/cron on the host.", "monitoring")
    writer = synapt.get("writer") or {}
    if writer.get("available") and writer.get("mode") != "off":
        outbox, last = writer.get("outbox") or {}, writer.get("last_run") or {}
        if outbox.get("dead") or outbox.get("rejected"):
            add("warning", "knowledge_writer_dead", "Synapt writes need attention",
                f"{outbox.get('dead', 0)} dead and {outbox.get('rejected', 0)} rejected document(s) in the outbox.",
                "Run 'python -m falloutassist_next.knowledge_writer --status' on the host and review last_error.",
                "monitoring")
        missing = [name for name, p in (writer.get("providers") or {}).items() if not p["provider_id"]]
        if writer.get("mode") == "push" and missing:
            add("warning", "knowledge_writer_provider", "A Synapt provider ID is missing",
                f"No provider ID is set for {' and '.join(missing)}, so none of those documents are sent.",
                "Add the ID under Connections → Synapt.", "monitoring")
        if outbox.get("held"):
            add("warning", "knowledge_writer_held", "Synapt documents need review",
                f"{outbox['held']} document(s) may contain a person's name and will not be sent until reviewed.",
                "Open Overview → Synapt documents, filter by Held, then approve or decline each one.", "monitoring")
        if last.get("trace_error"):
            add("warning", "knowledge_writer_trace", "Ingest traces are not reaching Langfuse",
                f"The last copy to Langfuse failed ({last['trace_error']}). Traces are still saved in the app.",
                "Check that Langfuse is running and its keys under Connections.", "monitoring")
        if last.get("send_errors"):
            add("warning", "knowledge_writer_errors", "Knowledge writer reported errors",
                str(last["send_errors"][-1])[:300], "Check the Synapt grant, credentials and the worker log.",
                "monitoring")
        waiting = _hours_since(outbox.get("oldest_waiting_at") or "")
        if writer.get("mode") == "push" and waiting is not None and waiting > 24:
            add("warning", "knowledge_writer_backlog", "Synapt outbox backlog is old",
                f"The oldest queued document has waited {waiting} h; {outbox.get('queued', 0)} queued.",
                "Check the 429 rate limit and knowledge_writer_batch.", "monitoring")
        unconfirmed = _hours_since(outbox.get("oldest_unconfirmed_at") or "")
        if unconfirmed is not None and unconfirmed > 24:
            add("warning", "knowledge_writer_unconfirmed", "Synapt ingest jobs are unconfirmed",
                f"A document accepted {unconfirmed} h ago has no indexed status yet.",
                "Check trident_ingest_status for the job id in the outbox.", "monitoring")
    up, down = view["feedback"]["up"], view["feedback"]["down"]
    if down >= THRESHOLDS["min_feedback"] and down / (up + down) >= THRESHOLDS["negative_feedback_share"]:
        add("warning", "negative_feedback", "Negative feedback is high",
            f"{down} of {up + down} votes in the last {view['window_hours']} h were 👎.",
            "Review the down-voted suggestions in Evals → Feedback.", "evals")
    if view["publishing"]["mode"] == "live":
        add("info", "publishing_live", "Live Jira publishing is on",
            "Scans may post comments on Jira tickets when the quality gate passes.",
            "Turn publishing off in Settings to switch scans to dry-run.", "settings")
    order = {"critical": 0, "warning": 1, "info": 2}
    return sorted(found, key=lambda item: order[item["severity"]])


def feedback_trend(days: int = 30) -> dict:
    start = (_now() - timedelta(days=days)).replace(hour=0, minute=0, second=0, microsecond=0)
    rows = storage.feedback_since(start.isoformat())
    daily = {(start + timedelta(days=index)).date().isoformat(): {"up": 0, "down": 0}
             for index in range(days + 1)}
    candidates: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        at = _parse_time(row["created_at"])
        if at and at.date().isoformat() in daily and row["vote"] in ("up", "down"):
            daily[at.date().isoformat()][row["vote"]] += 1
        candidates[row["candidate_key"]][row["vote"]] += 1
    worst = sorted(((key, votes["down"], votes["up"]) for key, votes in candidates.items() if votes["down"]),
                   key=lambda item: (-item[1], item[2]))[:10]
    return {"days": days, "total": len(rows),
            "up": sum(1 for row in rows if row["vote"] == "up"),
            "down": sum(1 for row in rows if row["vote"] == "down"),
            "daily": [{"date": date, **votes} for date, votes in daily.items()],
            "most_down_voted": [{"candidate_key": key, "down": d, "up": u} for key, d, u in worst],
            "recent_notes": [{"at": row["created_at"], "issue_key": row["issue_key"],
                              "candidate_key": row["candidate_key"], "vote": row["vote"],
                              "note": scrub(row["note"])[:500]}
                             for row in rows if row.get("note")][:15]}


def evaluation_reports() -> dict:
    """Reports written by evaluate_retrieval.py (default data/evaluation/report.json)."""
    directory = Path(os.getenv("EVALUATION_REPORT_DIR", "") or DATA_DIR / "evaluation")
    reports = []
    for path in sorted(directory.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)[:20]:
        try:
            data = json.loads(path.read_text("utf-8")[:5_000_000])
        except (OSError, ValueError):
            reports.append({"file": path.name, "error": "Report could not be read"})
            continue
        if not isinstance(data, dict) or "case_count" not in data:
            continue
        cases = [{key: case.get(key) for key in ("id", "hit", "recall", "reciprocal_rank", "elapsed_ms",
                                                   "returned_keys", "expected_source_keys")}
                 for case in data.get("cases") or [] if isinstance(case, dict)]
        reports.append({"file": path.name,
                        "written_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                        **{key: data.get(key) for key in ("case_count", "top_k", "hit_rate_at_k", "recall_at_k",
                                                          "mrr_at_k", "latency_ms", "scope")},
                        "cases": cases})
    return {"directory": str(directory), "reports": reports,
            "how_to_run": "python evaluate_retrieval.py --cases <verified.jsonl> --top-k 5 "
                          "--output data/evaluation/report-<date>.json"}
