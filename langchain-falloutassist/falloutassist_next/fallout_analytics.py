"""Checkpointed, read-only Jira reporting and bounded background investigations."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import uuid
from time import monotonic
from zoneinfo import ZoneInfo

from . import storage, fallout_context as context


def initialize(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS fallout_report_jobs (
      id TEXT PRIMARY KEY, status TEXT NOT NULL, query_text TEXT NOT NULL,
      end_at TEXT NOT NULL, timezone TEXT NOT NULL, cursor TEXT NOT NULL DEFAULT '',
      fetched INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL, error_type TEXT NOT NULL DEFAULT '',
      error_count INTEGER NOT NULL DEFAULT 0, next_attempt_at TEXT NOT NULL DEFAULT '');
    CREATE UNIQUE INDEX IF NOT EXISTS idx_fallout_active_job ON fallout_report_jobs ((1))
      WHERE status IN ('queued','collecting','investigating');
    CREATE TABLE IF NOT EXISTS fallout_report_facts (
      job_id TEXT NOT NULL, ticket_key TEXT NOT NULL, created_at TEXT NOT NULL,
      status TEXT NOT NULL, pattern_id TEXT NOT NULL, step TEXT NOT NULL,
      error TEXT NOT NULL, context_json TEXT NOT NULL,
      PRIMARY KEY(job_id,ticket_key));
    CREATE INDEX IF NOT EXISTS idx_fallout_facts_window ON fallout_report_facts(job_id,created_at);
    CREATE TABLE IF NOT EXISTS fallout_report_pages (
      job_id TEXT NOT NULL, token_hash TEXT NOT NULL, PRIMARY KEY(job_id,token_hash));
    CREATE TABLE IF NOT EXISTS fallout_report_snapshots (
      id TEXT PRIMARY KEY, job_id TEXT NOT NULL, end_at TEXT NOT NULL,
      generated_at TEXT NOT NULL, reconstructed INTEGER NOT NULL,
      payload_json TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS fallout_pattern_proposals (
      fingerprint TEXT PRIMARY KEY, pattern_id TEXT NOT NULL,
      representative_key TEXT NOT NULL, status TEXT NOT NULL,
      result_json TEXT NOT NULL DEFAULT '{}', updated_at TEXT NOT NULL);
    """)


def _month(value: datetime, shift=0):
    number = value.year * 12 + value.month - 1 + shift
    return value.replace(year=number // 12, month=number % 12 + 1, day=1,
                         hour=0, minute=0, second=0, microsecond=0)


def _utc(value):
    return value.astimezone(timezone.utc).isoformat()


def _historical_ends(end):
    return [_month(end, shift) for shift in range(-5, 1)]


def submit(now=None) -> dict:
    settings = storage.settings()
    now = now or datetime.now(timezone.utc)
    local = now.astimezone(ZoneInfo(settings["fallout_report_timezone"]))
    end = local
    start = min(_historical_ends(end)) - timedelta(days=60)
    # Broad date bounds cover Jira account timezone differences; exact bounds are applied locally.
    jql = ('project = SAC AND "Reporting Area" = "Order Fallout" '
           f'AND created >= "{_utc(start - timedelta(days=1))[:10]}" AND created <= "{_utc(end + timedelta(days=1))[:10]}" '
           'ORDER BY created ASC, key ASC')
    holder = uuid.uuid4().hex
    if not storage.claim_lease("fallout_report_submit", holder, 30):
        return {"busy": True}
    try:
        with storage.connect() as db:
            active = db.execute("SELECT id,status FROM fallout_report_jobs WHERE status IN "
                                "('queued','collecting','investigating')").fetchone()
            if active:
                return {**dict(active), "deduplicated": True}
            identifier, when = uuid.uuid4().hex, storage.utc_now()
            db.execute("INSERT INTO fallout_report_jobs(id,status,query_text,end_at,timezone,created_at,updated_at) "
                       "VALUES (?,?,?,?,?,?,?)", (identifier, "queued", jql, end.isoformat(),
                                                  settings["fallout_report_timezone"], when, when))
        storage.audit("system", "fallout_report_queued", identifier, {})
        return {"id": identifier, "status": "queued", "deduplicated": False}
    finally:
        storage.release_lease("fallout_report_submit", holder)


def job(identifier=None):
    with storage.connect() as db:
        row = (db.execute("SELECT * FROM fallout_report_jobs WHERE id=?", (identifier,)).fetchone()
               if identifier else db.execute("SELECT * FROM fallout_report_jobs ORDER BY created_at DESC LIMIT 1").fetchone())
    return dict(row) if row else None


def history():
    with storage.connect() as db:
        return [dict(row) for row in db.execute("SELECT id,end_at,generated_at,reconstructed FROM "
            "fallout_report_snapshots ORDER BY end_at DESC LIMIT 220")]


def report(identifier=None):
    with storage.connect() as db:
        row = (db.execute("SELECT * FROM fallout_report_snapshots WHERE id=?", (identifier,)).fetchone()
               if identifier else db.execute("SELECT * FROM fallout_report_snapshots ORDER BY end_at DESC LIMIT 1").fetchone())
        if not row:
            return None
        result = json.loads(row["payload_json"])
        for pattern in result["patterns"]:
            for variant in pattern["variants"]:
                fingerprint = variant.get("proposal_fingerprint")
                saved = db.execute("SELECT status,result_json,updated_at FROM fallout_pattern_proposals "
                                   "WHERE fingerprint=?", (fingerprint,)).fetchone() if fingerprint else None
                variant["suggestion"] = ({"status": saved["status"], "result": json.loads(saved["result_json"]),
                                           "updated_at": saved["updated_at"]} if saved else {"status": "not_investigated"})
        return result


def _signature(values):
    step = context.normalize_signature(values.get("step") or "")
    error = context.normalize_signature(values.get("error") or "")
    # Incomplete signatures remain visible but cannot merge unrelated unknown failures.
    return hashlib.sha256(json.dumps([step, error]).encode()).hexdigest(), step, error


def aggregate(facts, end, *, reconstructed=False):
    start, previous_start = end - timedelta(days=30), end - timedelta(days=60)
    groups, previous = {}, Counter()
    total, incomplete = 0, 0
    seen = set()
    for fact in facts:
        if fact["ticket_key"] in seen:
            continue
        seen.add(fact["ticket_key"])
        if "cancel" in fact["status"].casefold():
            continue
        created = datetime.fromisoformat(fact["created_at"])
        if previous_start <= created < start:
            previous[fact["pattern_id"]] += 1
        if not start <= created < end:
            continue
        total += 1
        if not fact["step"] or not fact["error"]:
            incomplete += 1
            continue
        group = groups.setdefault(fact["pattern_id"], {"id": fact["pattern_id"], "step": fact["step"],
            "error": fact["error"], "count": 0, "examples": [], "_variants": {}, "_breakdowns": defaultdict(Counter)})
        group["count"] += 1
        values = json.loads(fact["context_json"])["values"]
        dimensions = ("account_type", "billing_type", "order_type", "order_reason")
        signature = tuple(values.get(key) or "UNKNOWN" for key in dimensions)
        variant = group["_variants"].setdefault(signature, {"context": dict(zip(dimensions, signature)),
            "count": 0, "representative_key": fact["ticket_key"], "representative_created": fact["created_at"],
            "representative_context_hash": hashlib.sha256(storage._json(values).encode()).hexdigest()})
        variant["count"] += 1
        if fact["created_at"] > variant["representative_created"]:
            variant.update(representative_key=fact["ticket_key"], representative_created=fact["created_at"],
                           representative_context_hash=hashlib.sha256(storage._json(values).encode()).hexdigest())
        for key in dimensions:
            group["_breakdowns"][key][values.get(key) or "UNKNOWN"] += 1
        if len(group["examples"]) < 3:
            group["examples"].append(fact["ticket_key"])
    ordered = sorted(groups.values(), key=lambda g: (-g["count"], g["step"], g["error"], g["id"]))[:10]
    for rank, group in enumerate(ordered, 1):
        group.update(rank=rank, percentage=round(group["count"] * 100 / total, 2),
                     previous_count=previous[group["id"]], change_count=group["count"] - previous[group["id"]])
        group["variants"] = sorted(group.pop("_variants").values(), key=lambda v: (-v["count"], v["representative_key"]))
        group["breakdowns"] = {key: dict(value) for key, value in group.pop("_breakdowns").items()}
    return {"window_start": start.isoformat(), "window_end": end.isoformat(),
            "total_tickets": total, "incomplete_signature_tickets": incomplete, "patterns": ordered,
            "top10_count": sum(g["count"] for g in ordered), "reconstructed": reconstructed,
            "scope": "Distinct SAC Order Fallout tickets created in the window; currently cancelled tickets excluded",
            "status_basis": "Current Jira status at collection; historical status at creation is not reconstructed"}


def _evidence_fingerprint():
    digest = hashlib.sha256()
    with storage.connect() as db:
        from .okf import ineligibility
        for row in db.execute("SELECT d.source_key,d.content_hash,d.metadata_json,q.tier FROM source_docs d JOIN source_quality q "
                              "ON d.source_key=q.source_key AND d.source_type=q.source_type ORDER BY d.source_key"):
            digest.update(storage._json(dict(row)).encode())
            digest.update(storage._json(ineligibility(json.loads(row["metadata_json"]).get("okf"))).encode())
        for table in ("feedback", "workaround_outcomes"):
            for row in db.execute(f"SELECT * FROM {table} ORDER BY id"):
                digest.update(storage._json(dict(row)).encode())
    digest.update(storage._json(storage.settings()).encode())
    digest.update((storage.get_state("connection_version") or "").encode())
    return digest.hexdigest()


def _snapshot(run):
    end = datetime.fromisoformat(run["end_at"])
    ends = [*_historical_ends(end), end]
    evidence_version = _evidence_fingerprint()
    for boundary in dict.fromkeys(ends):
        reconstructed = boundary != end
        identifier = hashlib.sha256(boundary.isoformat().encode()).hexdigest()[:32]
        if reconstructed:
            with storage.connect() as db:
                if db.execute("SELECT id FROM fallout_report_snapshots WHERE id=?", (identifier,)).fetchone():
                    continue
        with storage.connect() as db:
            payload = aggregate(db.execute("SELECT * FROM fallout_report_facts WHERE job_id=?", (run["id"],)),
                                boundary, reconstructed=reconstructed)
        if not reconstructed and storage.settings()["fallout_report_suggestions_enabled"]:
            for pattern in payload["patterns"]:
                for variant in pattern["variants"][:3]:
                    signature = storage._json([pattern["id"], variant["context"], variant["representative_key"],
                                              variant["representative_context_hash"], evidence_version])
                    fingerprint = hashlib.sha256(signature.encode()).hexdigest()
                    variant["proposal_fingerprint"] = fingerprint
                    with storage.connect() as db:
                        db.execute("INSERT INTO fallout_pattern_proposals(fingerprint,pattern_id,representative_key,status,updated_at) "
                                   "VALUES (?,?,?,?,?) ON CONFLICT(fingerprint) DO UPDATE SET status=CASE "
                                   "WHEN fallout_pattern_proposals.status='failed' THEN 'pending' ELSE fallout_pattern_proposals.status END",
                                   (fingerprint, pattern["id"], variant["representative_key"], "pending", storage.utc_now()))
        payload.update(id=identifier, job_id=run["id"], generated_at=storage.utc_now(), complete=True,
                       timezone=run["timezone"], source_query=run["query_text"])
        with storage.connect() as db:
            db.execute("INSERT INTO fallout_report_snapshots(id,job_id,end_at,generated_at,reconstructed,payload_json) "
                       "VALUES (?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET job_id=excluded.job_id,"
                       "generated_at=excluded.generated_at,payload_json=excluded.payload_json",
                       (identifier, run["id"], _utc(boundary), payload["generated_at"], int(reconstructed), storage._json(payload)))
    with storage.connect() as db:
        db.execute("DELETE FROM fallout_report_snapshots WHERE end_at<?", (_utc(_month(end, -6)),))
        db.execute("DELETE FROM fallout_report_facts WHERE job_id<>?", (run["id"],))
        db.execute("DELETE FROM fallout_report_pages WHERE job_id<>?", (run["id"],))
        db.execute("DELETE FROM fallout_pattern_proposals WHERE updated_at<?", (_utc(_month(end, -6)),))
        db.execute("UPDATE fallout_report_jobs SET status='investigating',updated_at=? WHERE id=?", (storage.utc_now(), run["id"]))


def process_once(jira=None, investigate_fn=None, budget_seconds=240):
    from .plugins import JiraPlugin
    from .workflow import investigate
    holder = uuid.uuid4().hex
    if not storage.claim_lease("fallout_report", holder, max(300, budget_seconds + 30)):
        return {"busy": True}
    try:
        with storage.connect() as db:
            active = db.execute("SELECT * FROM fallout_report_jobs WHERE status IN "
                                "('queued','collecting','investigating') ORDER BY created_at LIMIT 1").fetchone()
        if not active:
            return {"idle": True}
        run = dict(active)
        if run["next_attempt_at"] and datetime.fromisoformat(run["next_attempt_at"]) > datetime.now(timezone.utc):
            return {"status": "retry_pending", "id": run["id"]}
        deadline = monotonic() + budget_seconds
        if run["status"] in {"queued", "collecting"}:
            jira = jira or JiraPlugin()
            while monotonic() < deadline:
                if not storage.claim_lease("fallout_report", holder, max(300, budget_seconds + 30)):
                    raise RuntimeError("Reporting lease lost")
                params = {"jql": run["query_text"], "maxResults": 100,
                          "fields": ",".join(["created", "status", "summary", *context.FIELDS.values()])}
                if run["cursor"]:
                    params["nextPageToken"] = run["cursor"]
                # Three attempts per pass; failure retains the cursor for the next daily worker pass.
                for attempt in range(3):
                    try:
                        page = jira._request("GET", "/rest/api/2/search/jql", params=params)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                token = page.get("nextPageToken") or ""
                if token and (token == run["cursor"] or not page.get("issues")):
                    raise ValueError("Jira pagination made no progress")
                if page.get("isLast") is False and not token:
                    raise ValueError("Jira returned an incomplete page without a continuation token")
                with storage.connect() as db:
                    if token:
                        token_hash = hashlib.sha256(token.encode()).hexdigest()
                        if db.execute("SELECT job_id FROM fallout_report_pages WHERE job_id=? AND token_hash=?",
                                      (run["id"], token_hash)).fetchone():
                            raise ValueError("Jira pagination repeated an earlier token")
                        db.execute("INSERT INTO fallout_report_pages(job_id,token_hash) VALUES (?,?)", (run["id"], token_hash))
                    for issue in page.get("issues", []):
                        extracted = context.extract(issue)
                        fields = issue.get("fields") or {}
                        created = context.timestamp(fields["created"])
                        pattern, step, error = _signature(extracted["values"])
                        db.execute("INSERT INTO fallout_report_facts(job_id,ticket_key,created_at,status,pattern_id,step,error,context_json) "
                                   "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(job_id,ticket_key) DO UPDATE SET "
                                   "created_at=excluded.created_at,status=excluded.status,pattern_id=excluded.pattern_id,"
                                   "step=excluded.step,error=excluded.error,context_json=excluded.context_json",
                                   (run["id"], issue["key"], _utc(datetime.fromisoformat(created)),
                                    extracted["ticket_identity"]["status"], pattern, step, error, storage._json(extracted)))
                    run["fetched"] += len(page.get("issues", []))
                    run["cursor"] = token
                    db.execute("UPDATE fallout_report_jobs SET status='collecting',cursor=?,fetched=?,updated_at=?,error_type='',error_count=0,next_attempt_at='' WHERE id=?",
                               (token, run["fetched"], storage.utc_now(), run["id"]))
                if not token:
                    _snapshot(run)
                    run["status"] = "investigating"
                    break
            if run["status"] != "investigating":
                return {"id": run["id"], "status": "collecting"}
        investigate_fn = investigate_fn or investigate
        current = report()
        fingerprints = [v["proposal_fingerprint"] for p in (current or {}).get("patterns", [])
                        for v in p["variants"] if v.get("proposal_fingerprint")]
        for fingerprint in fingerprints[:]:
            if monotonic() >= deadline:
                break
            with storage.connect() as db:
                saved = db.execute("SELECT * FROM fallout_pattern_proposals WHERE fingerprint=?", (fingerprint,)).fetchone()
            if not saved or saved["status"] != "pending":
                continue
            try:
                result = investigate_fn(saved["representative_key"], "fallout_report", publish=False)
                status = ("supported_proposal" if result.get("tier") == "high" and not result.get("review_required", True)
                          else "review_required" if result.get("source_keys") else "insufficient_evidence")
                result = {key: result.get(key) for key in ("investigation_id", "tier", "review_required", "source_keys", "source_details",
                    "draft", "reasons", "retrieval_route", "context_summary")}
                result["may_execute"] = False
            except Exception as exc:
                status, result = "failed", {"error_type": type(exc).__name__}
            with storage.connect() as db:
                db.execute("UPDATE fallout_pattern_proposals SET status=?,result_json=?,updated_at=? WHERE fingerprint=?",
                           (status, storage._json(result), storage.utc_now(), fingerprint))
            break  # At most one bounded LangGraph investigation per worker pass.
        with storage.connect() as db:
            remaining = any(db.execute("SELECT status FROM fallout_pattern_proposals WHERE fingerprint=?", (fp,)).fetchone()["status"] == "pending"
                            for fp in fingerprints)
            if not remaining:
                db.execute("UPDATE fallout_report_jobs SET status='complete',updated_at=? WHERE id=?", (storage.utc_now(), run["id"]))
        return {"id": run["id"], "status": "investigating" if remaining else "complete"}
    except Exception as exc:
        if 'run' in locals():
            with storage.connect() as db:
                attempts = run["error_count"] + 1
                db.execute("UPDATE fallout_report_jobs SET error_type=?,error_count=?,next_attempt_at=?,updated_at=?,status=? WHERE id=?",
                           (type(exc).__name__, attempts, (datetime.now(timezone.utc) + timedelta(seconds=30 * 2 ** (attempts - 1))).isoformat(),
                            storage.utc_now(), "failed" if attempts >= 3 else run["status"], run["id"]))
        return {"status": "retry_pending", "error_type": type(exc).__name__}
    finally:
        storage.release_lease("fallout_report", holder)


def scheduled_tick(now=None):
    settings = storage.settings()
    now = now or datetime.now(timezone.utc)
    local = now.astimezone(ZoneInfo(settings["fallout_report_timezone"]))
    hour, minute = map(int, settings["fallout_report_time"].split(":"))
    due = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
    recent = job()
    if settings["fallout_report_enabled"] and local >= due and (
            not recent or datetime.fromisoformat(recent["created_at"]) < due):
        submit(now)
    return process_once()
