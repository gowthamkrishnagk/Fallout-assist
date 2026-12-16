"""Dashboard, administration, preview, and signed feedback endpoints."""

from __future__ import annotations

import html
import base64
import json
import logging
import os
import re
import secrets
import uuid
from contextlib import asynccontextmanager
from urllib.parse import parse_qs, quote
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.responses import RedirectResponse
from itsdangerous import BadSignature, URLSafeSerializer
from requests import HTTPError, RequestException
from starlette.middleware.sessions import SessionMiddleware

from . import documents, storage, knowledge_router, progressive_reviews, api_docs, sop_bundle, ops
from . import fallout_analytics, resolution_page
from .config import PROJECT_DIR, config_value, database_backend, feedback_secret, session_secret
from .plugins import ISSUE_KEY, JiraPlugin, registry
from .specialist_registry import specialist_registry
from .service import clear_and_reingest, ingest_once, ingestion_state, scan_once
from .workflow import investigate

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    storage.initialize()
    _bootstrap_admin_from_environment()
    knowledge_router.resume_pending()
    progressive_reviews.dispatch()
    preparing = ops.prepare_long_windows()
    yield
    preparing.join(timeout=5)      # let it close the database before the process ends


app = FastAPI(title="FalloutAssist API", lifespan=lifespan)


def _secure_session_cookie() -> bool:
    override = os.getenv("SESSION_COOKIE_SECURE", "").strip().lower()
    # Preserve the old deployment origin as a cookie-security alias during upgrade.
    origin = os.getenv("APP_PUBLIC_BASE_URL", "") or os.getenv("ROVO_PUBLIC_BASE_URL", "")
    https_origin = origin.strip().lower().startswith("https://")
    return override == "true" or (override not in {"false", "0", "no"} and https_origin)


app.add_middleware(SessionMiddleware, secret_key=session_secret(),
                   session_cookie="fa_next_session", same_site="lax",
                   https_only=_secure_session_cookie())


def _bootstrap_admin_from_environment() -> None:
    """Optionally create the first admin from FALLOUTASSIST_ADMIN_USERNAME/PASSWORD."""
    username = os.getenv("FALLOUTASSIST_ADMIN_USERNAME", "").strip()
    password = os.getenv("FALLOUTASSIST_ADMIN_PASSWORD", "")
    if username and password and storage.user_count() == 0:
        storage.create_user(username, password, "admin", "bootstrap")


def _identity(user: dict) -> dict:
    # "email" stays the actor field used throughout the audit log.
    return {**user, "email": user["username"]}


def _current_user(request: Request) -> dict | None:
    """The signed-in dashboard user, or None. Deleted users lose their session."""
    user_id = request.session.get("user_id")
    user = storage.get_user(user_id) if user_id else None
    if user_id and not user:
        request.session.pop("user_id", None)
    return _identity(user) if user else None


def _csrf_token(request: Request) -> str:
    if "csrf" not in request.session:
        request.session["csrf"] = secrets.token_urlsafe(32)
    return request.session["csrf"]


def _check_csrf(request: Request, submitted: str = "") -> None:
    if _api_key_authenticated(request):
        return
    expected = request.session.get("csrf", "")
    received = submitted or request.headers.get("x-csrf-token", "")
    if not expected or not secrets.compare_digest(expected, received):
        raise HTTPException(403, "Invalid CSRF token")


_SERVICE_IDENTITY = {"id": "falloutassist-api", "username": "falloutassist_api",
                     "email": "falloutassist_api", "role": "admin"}


def _signed_in(request: Request) -> dict:
    if _api_key_authenticated(request):
        return dict(_SERVICE_IDENTITY)
    user = _current_user(request)
    if not user:
        raise HTTPException(401, "Sign in to FalloutAssist first")
    return user


def _viewer(request: Request) -> dict:
    """Any signed-in user (admin or viewer), or a valid service API key."""
    return _signed_in(request)


def _admin(request: Request) -> dict:
    """An admin user or a valid service API key; viewers are read-only."""
    user = _signed_in(request)
    if user["role"] != "admin":
        raise HTTPException(403, "This action needs an admin account")
    return user


def _api_key_authenticated(request: Request) -> bool:
    """Service calls use the FalloutAssist key; browser writes retain CSRF."""
    supplied = request.headers.get("authorization", "")
    if not supplied:
        return False
    token = supplied[7:].strip() if supplied.lower().startswith("bearer ") else ""
    if token and storage.validate_falloutassist_api_key(token):
        return True
    expected = config_value("KNOWLEDGE_ROUTER_API_KEY") or ""
    if len(expected) >= 32 and token and secrets.compare_digest(token.encode(), expected.encode()):
        return True
    raise HTTPException(401, "A valid FalloutAssist API key is required",
                        headers={"WWW-Authenticate": "Bearer"})


def _knowledge_actor(request: Request) -> str:
    """Require the separately configured key for downstream-agent requests."""
    if _api_key_authenticated(request):
        return "knowledge_agent"
    raise HTTPException(401, "A valid FalloutAssist API key is required",
                        headers={"WWW-Authenticate": "Bearer"})


def _signed(token: str) -> dict:
    secret = feedback_secret()
    if not secret:
        raise HTTPException(503, "Feedback links are not configured")
    try:
        data = URLSafeSerializer(secret, salt="falloutassist-feedback-v1").loads(token)
    except BadSignature as exc:
        raise HTTPException(400, "Invalid link") from exc
    if (not isinstance(data, dict) or data.get("vote") not in ("up", "down", "format")
        or not isinstance(data.get("issue"), str)
        or not isinstance(data.get("candidate"), str)
        or ("version" in data and not isinstance(data.get("version"), str))):
        raise HTTPException(400, "Invalid link")
    return data


@app.get("/")
def home():
    # Revalidate every load so a deployed UI change is never hidden by a stale cache.
    return FileResponse(PROJECT_DIR / "static" / "dashboard.html", headers={"Cache-Control": "no-cache"})


@app.get("/classic")
def classic_dashboard():
    """The earlier dashboard (agent chat, progressive reviews, fallout reports). Uses the same sign-in."""
    return FileResponse(PROJECT_DIR / "static" / "classic.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/session")
def me(request: Request):
    return {"user": _current_user(request), "csrf": _csrf_token(request),
            "needs_setup": storage.user_count() == 0,
            "password_rules": {"min": storage.PASSWORD_MIN, "max": storage.PASSWORD_MAX}}


def _start_session(request: Request, user: dict) -> dict:
    request.session.clear()  # new session identity after sign-in
    request.session["user_id"] = user["id"]
    return {"user": _identity(user), "csrf": _csrf_token(request)}


@app.post("/api/auth/setup")
def auth_setup(body: dict, request: Request):
    """Create the first admin. Only works while no dashboard user exists."""
    _check_csrf(request)
    if storage.user_count():
        raise HTTPException(409, "An admin already exists. Sign in instead.")
    try:
        user = storage.create_user(str(body.get("username", "")), body.get("password"), "admin", "setup")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _start_session(request, user)


@app.post("/api/auth/login")
def auth_login(body: dict, request: Request):
    _check_csrf(request)
    user, reason = storage.authenticate(str(body.get("username", "")), str(body.get("password", "")))
    if reason == "locked":
        raise HTTPException(429, f"Too many failed attempts. Try again in {storage.LOCKOUT_MINUTES} minutes.")
    if not user:
        raise HTTPException(401, "Wrong username or password")
    return _start_session(request, user)


@app.post("/api/auth/logout")
def auth_logout(request: Request):
    _check_csrf(request)
    request.session.clear()
    return {"ok": True, "csrf": _csrf_token(request)}


@app.post("/api/auth/password")
def auth_change_password(body: dict, request: Request, user: dict = Depends(_viewer)):
    """Change your own password; needs the current one."""
    _check_csrf(request)
    if user["id"] == _SERVICE_IDENTITY["id"]:
        raise HTTPException(400, "Service keys have no password")
    if not storage.verify_user_password(user["id"], str(body.get("current_password", ""))):
        raise HTTPException(400, "Current password is wrong")
    try:
        storage.update_user(user["id"], user["email"], password=body.get("new_password"))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"ok": True}


@app.get("/api/users")
def users_list(_: dict = Depends(_admin)):
    return {"users": storage.list_users(), "roles": list(storage.ROLES),
            "password_rules": {"min": storage.PASSWORD_MIN, "max": storage.PASSWORD_MAX}}


@app.post("/api/users", status_code=201)
def users_create(body: dict, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    try:
        return storage.create_user(str(body.get("username", "")), body.get("password"),
                                   str(body.get("role", "viewer")), admin["email"])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.put("/api/users/{user_id}")
def users_update(user_id: str, body: dict, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    try:
        user = storage.update_user(user_id, admin["email"],
                                   role=body.get("role") if "role" in body else None,
                                   password=body.get("password") if body.get("password") else None)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not user:
        raise HTTPException(404, "User not found")
    return user


@app.delete("/api/users/{user_id}")
def users_delete(user_id: str, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    if user_id == admin.get("id"):
        raise HTTPException(400, "You cannot delete your own account")
    try:
        if not storage.delete_user(user_id, admin["email"]):
            raise HTTPException(404, "User not found")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"ok": True}


@app.get("/api/dashboard")
def dashboard(_: dict = Depends(_viewer)):
    investigations = storage.latest_investigations(100)
    tiers = {tier: sum(1 for item in investigations if item["tier"] == tier)
             for tier in ("high", "medium", "low")}
    last_ingest = storage.latest_ingestion()
    jira_counts = storage.jira_ingestion_counts()
    return {"source_counts": storage.source_counts(),
            "ingest_running": storage.lease_active("jira_ingest"),
            "ingestion_state": ingestion_state(),
            "ingested_documents": len(storage.all_document_keys()),
            "usable_documents": storage.usable_document_count(),
            "last_ingest": last_ingest,
            "database_backend": database_backend(),
            # Non-secret values viewers need for links and read-only JQL display.
            "jira_base_url": config_value("JIRA_BASE_URL"),
            "history_jql": config_value("JIRA_INGEST_JQL"),
            "inflow_jql": config_value("JIRA_INFLOW_JQL"),
            "models": {"chat_provider": config_value("CHAT_PROVIDER"),
                       "chat_model": config_value("OPENAI_CHAT_MODEL"),
                       "azure_responses_deployment": config_value("AZURE_RESPONSES_DEPLOYMENT"),
                       "chat_deployment": config_value("AZURE_OPENAI_CHAT_DEPLOYMENT"),
                       "embedding": config_value("EMBEDDING_MODEL")},
            "uploaded_documents": len(documents.list_documents()),
            "jira_documents": jira_counts["stored"],
            "jira_ingestion": jira_counts,
            "recent_investigation_counts": tiers,
            "recent_feedback": len(storage.recent_feedback(100)),
            "settings": storage.settings(),
            "corpus_version": storage.get_state("corpus_version"),
            "plugins": registry.catalog(),
            "specialists": specialist_registry.catalog()}


@app.get("/api/documents")
def document_list(_: dict = Depends(_viewer)):
    return {"documents": documents.list_documents()}


@app.get("/api/fallout-reports")
def fallout_reports(snapshot_id: str = "", _: dict = Depends(_admin)):
    """Latest complete rolling-30-day top 10, historical snapshots and worker status."""
    result = fallout_analytics.report(snapshot_id or None)
    if snapshot_id and result is None:
        raise HTTPException(404, "Report snapshot not found")
    return {"report": result, "snapshots": fallout_analytics.history(), "job": fallout_analytics.job()}


@app.get("/api/fallout-reports/patterns/{pattern_id}")
def fallout_pattern(pattern_id: str, snapshot_id: str = "", _: dict = Depends(_admin)):
    """Business variants and gated suggestions for one ranked failure signature."""
    result = fallout_analytics.report(snapshot_id or None)
    pattern = next((p for p in (result or {}).get("patterns", []) if p["id"] == pattern_id), None)
    if not pattern:
        raise HTTPException(404, "Pattern not found in this report")
    return pattern


@app.post("/api/fallout-reports/refresh", status_code=202)
def fallout_report_refresh(request: Request, _: dict = Depends(_admin)):
    """Queue a read-only report refresh; a dedicated analytics worker performs the work."""
    _check_csrf(request)
    result = fallout_analytics.submit()
    if result.get("busy"):
        raise HTTPException(409, "Another reporting submission is in progress")
    return {**result, "status_url": f"/api/fallout-reports/jobs/{result['id']}"}


@app.get("/api/fallout-reports/jobs/{job_id}")
def fallout_report_job(job_id: str, _: dict = Depends(_admin)):
    result = fallout_analytics.job(job_id)
    if not result:
        raise HTTPException(404, "Report job not found")
    return result


@app.post("/api/embedding/check")
def embedding_check(_: dict = Depends(_admin)):
    """Make one explicit, bounded embedding request for the configuration alert."""
    from .history import _embeddings_for_model
    model = config_value("EMBEDDING_MODEL")
    try:
        vector = _embeddings_for_model(model).embed_query(
            "FalloutAssist embedding connectivity check")
        if not vector:
            raise RuntimeError("The embedding service returned an empty vector")
        return {"ok": True, "model": model, "dimensions": len(vector)}
    except Exception as exc:
        logger.exception("Embedding connectivity check failed (%s)", type(exc).__name__)
        return {"ok": False, "model": model, "error_type": type(exc).__name__,
                "message": "Embedding check failed. Verify the embedding deployment, endpoint, credentials, and quota."}


@app.get("/api/documents/okf-template", response_class=FileResponse,
         responses={200: {"content": {"text/markdown": {"schema": {"type": "string"}}}}})
def document_okf_template(_: dict = Depends(_admin)):
    """Download a draft OKF SOP template; fill in real evidence before use."""
    return FileResponse(PROJECT_DIR / "docs" / "examples" / "okf-sop-template.md",
                        media_type="text/markdown", filename="okf-sop-template.md")


@app.post("/api/documents")
def document_upload(request: Request, file: UploadFile = File(...), title: str = Form(""),
                    kind: str = Form("document"), step: str = Form(""), error: str = Form(""),
                    order_type: str = Form(""), order_reason: str = Form(""), release: str = Form(""),
                    metadata_json: str = Form("", description="Optional SOP metadata JSON: type, status, version, tags, description, source_url and stale_after. Selected values override those fields in an OKF file; omitted values are preserved."),
                    admin: dict = Depends(_admin)):
    _check_csrf(request)
    try:
        if file.size is not None and file.size > documents.MAX_FILE_BYTES:
            raise HTTPException(413, "Files are limited to 10 MB.")
        if len(metadata_json) > 16384:
            raise ValueError("Upload metadata is limited to 16,384 characters.")
        try:
            metadata = json.loads(metadata_json) if metadata_json.strip() else None
        except json.JSONDecodeError as exc:
            raise ValueError("Upload metadata must be a valid JSON object.") from exc
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Upload metadata must be a JSON object.")
        content = file.file.read(documents.MAX_FILE_BYTES + 1)
        return documents.add_document(file.filename or "", content, title, kind,
                                      {"step": step, "error": error, "order_type": order_type,
                                       "order_reason": order_reason, "release": release}, admin["email"], metadata=metadata)
    except documents.IndexBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        file.file.close()


@app.get("/api/documents/knowledge-files/{name}", response_class=FileResponse,
         responses={200: {"content": {"text/markdown": {"schema": {"type": "string"}}}}})
def knowledge_navigation(name: Literal["index", "log", "procedures"], _: dict = Depends(_admin)):
    """Download the managed knowledge contents page, change log or procedure listing."""
    relative = {"index": "index.md", "log": "log.md", "procedures": "procedures/index.md"}[name]
    path = sop_bundle.root() / relative
    if not path.is_file():
        raise HTTPException(404, "No knowledge navigation file yet. Upload an SOP first.")
    return FileResponse(path, media_type="text/markdown", filename=path.name)


@app.get("/api/documents/{document_id}")
def document_detail(document_id: str, _: dict = Depends(_viewer)):
    item = documents.document(document_id)
    if item is None:
        raise HTTPException(404, "Document not found")
    return item


@app.get("/api/documents/{document_id}/file")
def document_file(document_id: str, _: dict = Depends(_viewer)):
    item = documents.document(document_id, include_file=True)
    if item is None:
        raise HTTPException(404, "Document not found")
    return Response(base64.b64decode(item["file_base64"]), media_type=item["media_type"],
                    headers={"Content-Disposition": "attachment; filename*=UTF-8''" + quote(item["filename"], safe=""),
                             "X-Content-Type-Options": "nosniff"})


@app.get("/api/documents/{document_id}/okf", response_class=Response,
         responses={200: {"content": {"text/markdown": {"schema": {"type": "string"}}}}})
def document_okf_export(document_id: str, request: Request, _: dict = Depends(_admin)):
    """Export an uploaded document as OKF Markdown, retaining source text and context."""
    item = documents.document(document_id)
    if item is None:
        raise HTTPException(404, "Document not found")
    original_url = str(request.base_url).rstrip("/") + f"/api/documents/{document_id}/file"
    return Response(documents.export_okf(item, original_url), media_type="text/markdown",
                    headers={"Content-Disposition": f'attachment; filename="{document_id}.okf.md"',
                             "X-Content-Type-Options": "nosniff"})


@app.post("/api/documents/{document_id}/index")
def document_reindex(document_id: str, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    try:
        item = documents.retry_index(document_id, admin["email"])
    except documents.IndexBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    if item is None:
        raise HTTPException(404, "Document not found")
    return item


@app.delete("/api/documents/{document_id}")
def document_delete(document_id: str, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    try:
        deleted = documents.delete_document(document_id, admin["email"])
    except documents.IndexBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc
    if not deleted:
        raise HTTPException(404, "Document not found")
    return {"ok": True}


@app.get("/api/sources")
def sources(tier: str = "", limit: int = 100, offset: int = 0,
            _: dict = Depends(_viewer)):
    if tier not in ("", "high", "medium", "low") or not 1 <= limit <= 500 or offset < 0:
        raise HTTPException(400, "Invalid source filter")
    return {"rows": storage.source_rows(tier, limit, offset), "counts": storage.source_counts()}


@app.get("/api/sources/{source_key}")
def source_detail(source_key: str, _: dict = Depends(_viewer)):
    item = storage.source_detail(source_key)
    if not item:
        raise HTTPException(404, "Source not found")
    return item


@app.get("/api/workarounds")
def workarounds(order_reason: str = "", step: str = "", error: str = "",
                issue_key: str = "", limit: int = 100, _: dict = Depends(_viewer)):
    issue_key = issue_key.strip().upper()
    if (not 1 <= limit <= 250 or any(len(value) > 300 for value in (order_reason, step, error))
            or (issue_key and not ISSUE_KEY.fullmatch(issue_key))):
        raise HTTPException(400, "Invalid workaround filter")
    return {"patterns": storage.workaround_rows(order_reason, step, error, limit,
                                                issue_key=issue_key)}


@app.post("/api/workaround-versions/{version_id}/outcomes")
def record_workaround_outcome(version_id: str, body: dict, request: Request,
                              admin: dict = Depends(_admin)):
    _check_csrf(request)
    try:
        return storage.record_workaround_outcome(
            version_id, str(body.get("source_kind", "human")),
            str(body.get("outcome", "unknown")), body.get("verified", False),
            str(body.get("release", "")), str(body.get("evidence", "")),
            str(body.get("external_reference", "")), admin["email"])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/workaround-versions/{version_id}")
def workaround_version_detail(version_id: str, _: dict = Depends(_viewer)):
    """Serve source comments and valid saved synthesis without starting model work."""
    version = storage.workaround_version(version_id)
    if not version:
        raise HTTPException(404, "Workaround version not found")
    from .synthesis import cached_synthesis, source_evidence
    return {"version_id": version_id, "original_comments": source_evidence(version),
            "saved_synthesis": cached_synthesis(version)}


@app.post("/api/workaround-versions/{version_id}/synthesis")
def workaround_synthesis(version_id: str, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    version = storage.workaround_version(version_id)
    if not version:
        raise HTTPException(404, "Workaround version not found")
    from .synthesis import prepare_synthesis, source_evidence
    return {**prepare_synthesis(version, admin["email"]),
            "original_comments": source_evidence(version)}


@app.get("/api/investigations")
def investigations(limit: int = 100, _: dict = Depends(_viewer)):
    if not 1 <= limit <= 500:
        raise HTTPException(400, "Invalid limit")
    return storage.latest_investigations(limit)


@app.get("/api/investigations/{investigation_id}")
def investigation(investigation_id: str, _: dict = Depends(_viewer)):
    item = storage.investigation(investigation_id)
    if not item:
        raise HTTPException(404, "Investigation not found")
    for source, target in (("reason_json", "reasons"), ("source_keys_json", "source_keys"),
                           ("settings_json", "settings"), ("rerank_json", "rerank")):
        item[target] = json.loads(item.pop(source))
    item["specialist_findings"] = item["settings"].get("specialist_findings", {})
    item["specialists"] = item["settings"].get("specialists", ["jira"])
    item["supervisor_summary"] = item["settings"].get("supervisor_summary", "")
    item["branch_drafts"] = item["settings"].get("branch_drafts", {})
    item["branch_agreement"] = item["settings"].get("branch_agreement", "")
    item["supervisor_result"] = item["settings"].get("supervisor_result", {})
    item["retrieval_route"] = item["settings"].get("retrieval_route", [])
    item["review_required"] = item["settings"].get("review_required", item["tier"] == "low")
    item["source_details"] = item["settings"].get("source_details", [])
    item["llm_calls"] = item["settings"].get("llm_calls", [])
    return item


@app.get("/api/ops/overview")
def ops_overview(hours: int = 24, _: dict = Depends(_viewer)):
    """Read-only monitoring summary and derived alerts for a time window."""
    if not 1 <= hours <= 2160:
        raise HTTPException(400, "hours must be between 1 and 2160")
    return ops.live_overview(hours)


@app.get("/api/ops/synapt-documents")
def ops_synapt_documents(key: str = "", status: str = "", limit: int = 50, user: dict = Depends(_viewer)):
    """Documents for Synapt and, for one ticket key, where it is and its ingest trace."""
    from . import knowledge_writer
    if not 1 <= limit <= 200:
        raise HTTPException(400, "limit must be between 1 and 200")
    if key.strip():
        return knowledge_writer.where_is(key[:45])
    # Held text may contain personal data, so only admins, who review it, receive it.
    return {"documents": knowledge_writer.documents(status=status[:20], limit=limit,
                                                    with_content=user["role"] == "admin")}


@app.post("/api/ops/synapt-documents/{document_id}/review")
def ops_review_synapt_document(document_id: str, body: dict, request: Request, admin: dict = Depends(_admin)):
    """Approve (optionally corrected) or decline a document held for review."""
    _check_csrf(request)
    from . import knowledge_writer
    content = body.get("content")
    if content is not None and not isinstance(content, str):
        raise HTTPException(400, "content must be text")
    try:
        return knowledge_writer.review(document_id, str(body.get("action", "")), admin["email"],
                                       str(body.get("content_hash", "")), content)
    except KeyError:
        raise HTTPException(404, "Document not found") from None
    except knowledge_writer.ReviewConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@app.get("/api/ops/investigations")
def ops_investigations(limit: int = 100, tier: str = "", status: str = "", review: str = "",
                       issue: str = "", failed: bool = False, _: dict = Depends(_viewer)):
    """Compact investigation list with retrieval-route stage statuses for tracing."""
    if (not 1 <= limit <= 500 or tier not in ("", "high", "medium", "low")
            or review not in ("", "yes", "no") or len(status) > 40 or len(issue) > 45):
        raise HTTPException(400, "Invalid investigation filter")
    return {"rows": ops.investigation_rows(limit, tier, status, review, issue, failed)}


@app.get("/api/ops/feedback-trend")
def ops_feedback_trend(days: int = 30, _: dict = Depends(_viewer)):
    if not 1 <= days <= 180:
        raise HTTPException(400, "days must be between 1 and 180")
    return ops.feedback_trend(days)


@app.get("/api/ops/evaluations")
def ops_evaluations(_: dict = Depends(_viewer)):
    """Retrieval evaluation reports written by evaluate_retrieval.py on this host."""
    return ops.evaluation_reports()


@app.get("/api/feedback")
def feedback_list(limit: int = 100, _: dict = Depends(_viewer)):
    if not 1 <= limit <= 500:
        raise HTTPException(400, "Invalid limit")
    return storage.recent_feedback(limit)


@app.get("/api/audit")
def audit_list(limit: int = 100, _: dict = Depends(_viewer)):
    if not 1 <= limit <= 500:
        raise HTTPException(400, "Invalid limit")
    return storage.recent_audit(limit)


@app.get("/api/audit/verify")
def audit_verify(_: dict = Depends(_viewer)):
    return storage.verify_audit()


@app.get("/api/settings")
def get_settings(_: dict = Depends(_viewer)):
    return storage.settings()


@app.put("/api/settings")
def put_settings(body: dict, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    try:
        changes = dict(body)
        # Translate legacy minute-based clients unless they send the newer
        # seconds setting explicitly.
        if "scan_interval_minutes" in changes and "scan_interval_seconds" not in changes:
            changes["scan_interval_seconds"] = changes["scan_interval_minutes"] * 60
        return storage.update_settings(changes, admin["email"])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/connections")
def get_connections(_: dict = Depends(_admin)):
    return storage.connection_snapshot()


@app.post("/api/knowledge/jobs", status_code=202)
def start_knowledge_job(body: dict, request: Request, actor: str = Depends(_knowledge_actor)):
    """Queue a FalloutAssist knowledge package; this route is read-only."""
    if actor != "knowledge_agent":
        _check_csrf(request)
    issue_key = str(body.get("issue_key", "")).strip().upper()
    source_keys = body.get("source_keys", [])
    if not ISSUE_KEY.fullmatch(issue_key):
        raise HTTPException(400, "Enter a valid Jira ticket key.")
    if source_keys != []:
        raise HTTPException(400, "Submit issue_key only; independent agent source selection has been removed.")
    try:
        result = knowledge_router.submit(issue_key, actor)
    except RuntimeError as exc:
        raise HTTPException(429, str(exc), headers={"Retry-After": "10"}) from exc
    storage.audit(actor, "knowledge_package_requested", issue_key,
                  {"job_id": result["job_id"], "deduplicated": result["deduplicated"]})
    result["status_url"] = f"/api/knowledge/jobs/{result['job_id']}"
    return result


@app.get("/api/knowledge/jobs/{job_id}")
def get_knowledge_job(job_id: str, _: str = Depends(_knowledge_actor)):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(404, "Knowledge job not found.")
    result = knowledge_router.get_job(job_id)
    if not result:
        raise HTTPException(404, "Knowledge job not found.")
    return result


@app.post("/api/semantic-cache/clear")
def clear_semantic_cache(request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    storage.clear_semantic_cache(admin["email"])
    if storage.settings()["semantic_cache_backend"] == "redis":
        try:
            from .redis_cache import clear_remote
            clear_remote()
        except Exception as exc:
            storage.audit(admin["email"], "semantic_cache_remote_clear_failed", "reranker",
                          {"error_type": type(exc).__name__})
            return {"ok": True, "warning": "Scores invalidated for all workers. Redis entries could not be removed and will expire by TTL."}
    return {"ok": True}


def _check_synapt_provider(provider: str) -> dict:
    from . import synapt
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}", provider):
        raise HTTPException(400, "A Synapt provider ID may contain only letters, digits and _ . : -")
    try:
        return synapt.check_provider(provider)
    except synapt.SynaptError as exc:
        raise HTTPException(400, f"Synapt did not accept provider {provider}: {str(exc)[:200]}") from exc


@app.post("/api/connections/test-synapt")
def test_synapt_provider(body: dict, request: Request, _: dict = Depends(_admin)):
    """Read a Synapt provider's document count, to check its ID and our access."""
    _check_csrf(request)
    return _check_synapt_provider(str(body.get("provider_id", "")).strip())


@app.post("/api/connections/test-jql")
def test_jql(body: dict, request: Request, _: dict = Depends(_admin)):
    _check_csrf(request)
    kind = str(body.get("kind", ""))
    jql = str(body.get("jql", "")).strip()
    if kind not in {"history", "inflow"}:
        raise HTTPException(400, "Choose a history or inflow query")
    if not jql or len(jql) > 4000:
        raise HTTPException(400, "Enter a JQL query up to 4,000 characters")
    try:
        return {**JiraPlugin().test_jql(jql), "jql": jql, "kind": kind}
    except HTTPError as exc:
        response = exc.response
        message = "Jira rejected the request"
        if response is not None and response.status_code == 400:
            try:
                payload = response.json()
                errors = payload.get("errorMessages") or []
                message = "; ".join(str(error) for error in errors)[:300] or "Check the JQL syntax and field names"
            except ValueError:
                message = "Check the JQL syntax and field names"
            raise HTTPException(400, f"JQL is invalid: {message}") from exc
        if response is not None and response.status_code in {401, 403}:
            raise HTTPException(400, "Jira rejected the saved credentials or search permissions") from exc
        raise HTTPException(502, "Jira could not complete the query check") from exc
    except RequestException as exc:
        raise HTTPException(502, "Could not connect to Jira. Check the Jira URL and network settings") from exc
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.put("/api/connections")
def put_connections(body: dict, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    saved = storage.connection_snapshot()["values"]
    for key in ("SYNAPT_TICKET_PROVIDER_ID", "SYNAPT_SOP_PROVIDER_ID"):
        provider = body.get(key)
        # A mistyped id would send documents, which cannot be deleted, to the wrong place.
        if isinstance(provider, str) and provider.strip() and provider.strip() != saved.get(key):
            _check_synapt_provider(provider.strip())
    try:
        return storage.update_connection_config(body, admin["email"])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/falloutassist-api-keys")
def get_falloutassist_api_keys(_: dict = Depends(_admin)):
    """List named key metadata only; plaintext keys are never returned here."""
    return storage.falloutassist_api_keys()


@app.post("/api/falloutassist-api-keys", status_code=201)
def create_falloutassist_api_key(body: dict, request: Request,
                                 admin: dict = Depends(_admin)):
    _check_csrf(request)
    try:
        return storage.create_falloutassist_api_key(str(body.get("name", "")), admin["email"])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/falloutassist-api-keys/{key_id}")
def delete_falloutassist_api_key(key_id: str, request: Request,
                                 admin: dict = Depends(_admin)):
    _check_csrf(request)
    if not re.fullmatch(r"[0-9a-f]{32}", key_id):
        raise HTTPException(404, "FalloutAssist API key not found")
    if not storage.revoke_falloutassist_api_key(key_id, admin["email"]):
        raise HTTPException(404, "FalloutAssist API key not found")
    return {"ok": True}


@app.post("/api/ingest")
def ingest(body: dict, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    full = body.get("full", False)
    if not isinstance(full, bool):
        raise HTTPException(400, "full must be true or false")
    return ingest_once(admin["email"], full=full)


@app.post("/api/chat")
def chat_turn(body: dict, request: Request, user: dict = Depends(_viewer)):
    """One read-only chat turn; returns the answer, every tool call made, and citations."""
    _check_csrf(request)
    from . import chat
    try:
        return chat.answer(body.get("messages"), user["email"], storage.settings()["langfuse_enabled"])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/ingest/reset")
def ingest_reset(body: dict, request: Request, admin: dict = Depends(_admin)):
    """Clear all ingested Jira history and rebuild it from the saved history JQL."""
    _check_csrf(request)
    if body.get("confirm") != "CLEAR":
        raise HTTPException(400, 'Send {"confirm": "CLEAR"} to clear and re-ingest Jira history')
    try:
        return clear_and_reingest(admin["email"])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/ingestion/status")
def ingestion_status(_: dict = Depends(_viewer)):
    """Stored Jira totals, latest completed ingest metrics and current configuration."""
    return {"running": storage.lease_active("jira_ingest"),
            # running | waiting_for_lease | stale_recoverable | failed | completed | idle
            "state": ingestion_state(),
            "totals": storage.jira_ingestion_counts(),
            "last_completed_run": storage.latest_ingestion(),
            "configuration": {"history_jql": config_value("JIRA_INGEST_JQL"),
                              "inflow_jql": config_value("JIRA_INFLOW_JQL"),
                              "settings": storage.settings()}}


@app.post("/api/scan")
def scan(request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    return scan_once(admin["email"])


@app.post("/api/preview")
def preview(body: dict, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    return investigate(str(body.get("issue_key", "")), admin["email"], publish=False,
                       local_only=body.get("local_only") is True)


@app.post("/api/progressive-reviews", status_code=202)
def start_progressive_review(body: dict, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    publish = body.get("publish", False)
    if not isinstance(publish, bool):
        raise HTTPException(400, "Publish must be true or false")
    try:
        return progressive_reviews.submit(str(body.get("issue_key", "")), admin["email"], publish=publish)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(429, str(exc)) from exc


@app.post("/api/agent-chat")
def agent_chat(body: dict, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    from .agent_chat import respond
    try:
        return respond(body.get('message', ''), body.get('previous_key', ''),
                       body.get('previous_job', ''), admin['email'])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(429, str(exc)) from exc


@app.post("/api/chat-model/check")
def check_chat_model(request: Request, _: dict = Depends(_admin)):
    _check_csrf(request)
    from .agent import chat_model
    from .execution import call
    try:
        model = chat_model(0.0, timeout=20)
        call(model.invoke, 25, "Reply OK.")
        return {"ok": True, "message": "Chat model responded successfully."}
    except Exception as exc:
        return {"ok": False, "error_type": type(exc).__name__,
                "message": "Chat model check failed. Check the selected provider, endpoint, deployment, key, permissions and network."}


@app.get("/api/progressive-reviews")
def find_progressive_review(issue_key: str, investigation_id: str, _: dict = Depends(_admin)):
    key = issue_key.strip().upper()
    if not ISSUE_KEY.fullmatch(key) or not re.fullmatch(r"[0-9a-f]{32}", investigation_id):
        raise HTTPException(400, "Enter a valid ticket and investigation ID")
    job_id = storage.progressive_review_for_investigation(key, investigation_id)
    return {"job": progressive_reviews.public_job(job_id) if job_id else None}


@app.get("/api/progressive-reviews/{job_id}")
def get_progressive_review(job_id: str, _: dict = Depends(_admin)):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(404, "Review not found")
    result = progressive_reviews.public_job(job_id)
    if result is None:
        raise HTTPException(404, "Review not found")
    progressive_reviews.dispatch()
    return result


@app.get("/api/rules")
def list_rules(_: dict = Depends(_viewer)):
    return storage.rules()


@app.post("/api/rules")
def create_rule(body: dict, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    pattern = str(body.get("error_pattern", "")).strip()
    text = str(body.get("workaround_text", "")).strip()
    if not pattern or not text or len(pattern) > 500 or len(text) > 8000:
        raise HTTPException(400, "Error pattern and workaround text are required")
    try:
        re.compile(pattern)
    except re.error as exc:
        raise HTTPException(400, "Invalid error pattern") from exc
    item = {"id": uuid.uuid4().hex, "status": "draft", "error_pattern": pattern,
            "failed_step": str(body.get("failed_step", ""))[:300],
            "order_type": str(body.get("order_type", ""))[:200],
            "workaround_text": text, "created_by": admin["email"]}
    item["match"] = {"error_description": {"op": "matches_pattern", "pattern": pattern}}
    if item["failed_step"]:
        item["match"]["failed_step"] = {"op": "equals", "value": item["failed_step"]}
    if item["order_type"]:
        item["match"]["order_type"] = {"op": "equals", "value": item["order_type"]}
    storage.save_rule(item)
    return item


@app.post("/api/rules/{rule_id}/approve")
def approve_rule(rule_id: str, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    selected = next((r for r in storage.rules() if r["id"] == rule_id), None)
    if not selected:
        raise HTTPException(404, "Rule not found")
    if any(r["id"] != rule_id and r["status"] == "approved"
           and r["match"] == selected["match"] for r in storage.rules()):
        raise HTTPException(409, "An approved rule has the same match conditions")
    if not storage.set_rule_status(rule_id, "approved", admin["email"]):
        raise HTTPException(404, "Rule not found")
    storage.set_state("corpus_version", storage.utc_now())
    return {"ok": True}


@app.post("/api/rules/{rule_id}/deprecate")
def deprecate_rule(rule_id: str, request: Request, admin: dict = Depends(_admin)):
    _check_csrf(request)
    if not storage.set_rule_status(rule_id, "deprecated", admin["email"]):
        raise HTTPException(404, "Rule not found")
    storage.set_state("corpus_version", storage.utc_now())
    return {"ok": True}


@app.get("/feedback/{token}")
def feedback_page(token: str, request: Request):
    data = _signed(token)
    if data["vote"] == "format":
        raise HTTPException(400, "Use the resolution link")
    title = "Helpful" if data["vote"] == "up" else "Needs improvement"
    identity = f"{html.escape(data['issue'])} / {html.escape(data['candidate'])}"
    csrf = html.escape(_csrf_token(request))
    content = ("<p>No FalloutAssist sign-in is required.</p>"
               f"<form method='post' action='/feedback/{html.escape(token)}'>"
               f"<input type='hidden' name='csrf' value='{csrf}'>"
               "<label>Optional correction or note<br><textarea name='note' maxlength='4000'></textarea></label>"
               f"<p><button type='submit'>Submit {title.lower()} feedback</button></p></form>")
    return HTMLResponse(f"<!doctype html><meta name='viewport' content='width=device-width'>"
                        f"<title>FalloutAssist feedback</title><main><h1>{title}</h1>"
                        f"<p>{identity}</p>{content}</main>", headers={"Cache-Control": "no-store"})


@app.post("/feedback/{token}")
async def record_feedback(token: str, request: Request):
    data = _signed(token)
    if data["vote"] not in ("up", "down"):
        raise HTTPException(400, "Invalid feedback link")
    raw = await request.body()
    if len(raw) > 5000:
        raise HTTPException(413, "Form too large")
    form = parse_qs(raw.decode("utf-8", errors="replace"))
    _check_csrf(request, (form.get("csrf") or [""])[0])
    note = (form.get("note") or [""])[0][:4000]
    publication = storage.publication(data["issue"])
    investigation = (storage.investigation(publication["investigation_id"])
                     if publication else None)
    feedback_id, created = storage.add_feedback(
        data["issue"], data["candidate"], data["vote"], note,
        "open-access", investigation["id"] if investigation else None,
        investigation["query_step"] if investigation else "",
        investigation["query_error"] if investigation else "", data.get("version", ""))
    message = "Feedback recorded." if created else "You already submitted feedback for this workaround version."
    return HTMLResponse(f"<!doctype html><title>FalloutAssist feedback</title>"
                        f"<main><h1>{html.escape(message)}</h1><p>Reference {feedback_id}</p>"
                        "<a href='/'>Dashboard</a></main>", headers={"Cache-Control": "no-store"})


@app.get("/resolution/{token}")
def resolution_template(token: str, request: Request):
    data = _signed(token)
    if data["vote"] != "format":
        raise HTTPException(400, "Invalid resolution link")
    try:
        _, issue = registry.get("jira").issue(data["issue"])
    except RequestException as exc:
        raise HTTPException(502, "Jira could not be reached. Reload this page in a minute.") from exc
    # Pre-fill from the fix that is on the ticket now, so the two can't disagree.
    publication = storage.publication(issue["key"])
    investigation = storage.investigation(publication["investigation_id"]) if publication else None
    template, prefilled = resolution_page.build_template(
        issue["query_text"], (investigation or {}).get("comment_body") or "")
    matched = data["candidate"] if ISSUE_KEY.fullmatch(data["candidate"]) else ""  # not an SOP passage id
    return HTMLResponse(resolution_page.render(issue["key"], template, prefilled, matched),
                        headers={"Cache-Control": "no-store"})


api_docs.configure_api_docs(app)
