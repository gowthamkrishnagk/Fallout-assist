"""Standalone Jira-only application configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
DATABASE_PATH = DATA_DIR / "falloutassist.sqlite3"
VECTOR_DIR = DATA_DIR / "vectors"
load_dotenv(PROJECT_DIR / ".env", override=False)


def database_backend() -> str:
    backend = os.getenv("DATABASE_BACKEND", "postgres").strip().lower()
    if backend not in {"postgres", "sqlite"}:
        raise ValueError("DATABASE_BACKEND must be postgres or sqlite")
    return backend

DEFAULTS = {
    # Four separate cut-offs, widest first: cheap candidates per source, the combined
    # eligible pool, the shortlist the relevance model scores, and the sources cited.
    "retrieval_top_k": 40,
    "rerank_pool_k": 30,
    "rerank_shortlist_k": 12,
    "jira_review_top_k": 5,
    "rovo_retrieval_budget_seconds": 8,
    # Measured on production (Oct 2026): local search p50 14 s, p95 37 s, max 47 s;
    # relevance scoring p95 9 s on success with timeouts at the old 10 s cap.
    # 0 = automatic: local search may use the remaining investigation budget (minus
    # 20 s for assessment), as before. Under concurrent reviews local search is
    # CPU-bound and slows proportionally, so a fixed cap is opt-in.
    "local_search_timeout_seconds": 0,
    # Legacy key: saved by older clients but never enforced. Kept so saved settings
    # stay valid; local_search_timeout_seconds is the limit actually applied.
    "local_retrieval_timeout_seconds": 10,
    "routing_rerank_timeout_seconds": 25,
    "investigation_timeout_seconds": 150,
    "routing_min_sources": 1,
    "routing_min_llm_relevance": 0.75,
    "rovo_mcp_always_search": True,
    "synapt_mode": "fallback",
    "synapt_retrieval_budget_seconds": 15,
    # Knowledge writer (knowledge_writer.py): Jira → 8010-shape ticket index → Synapt outbox.
    # off | dry_run (render and queue only) | push. Interval 0 = not run by the worker.
    "knowledge_writer_mode": "off",
    "knowledge_writer_interval_minutes": 15,
    "knowledge_writer_window_minutes": 180,
    "knowledge_writer_batch": 20,
    # Days after resolution that a ticket expires in Synapt. 0 = never. Synapt fixes a
    # document's expiry when it is sent, so a change only affects documents sent later.
    # Uploaded SOPs have no such setting on purpose: they never expire.
    "synapt_ticket_ttl_days": 0,
    "related_ticket_lookup_enabled": True,
    "related_ticket_timeout_seconds": 8,
    "related_ticket_limit": 5,
    # Exact-reference context: projects searched, resolved/closed history window, how many
    # related tickets get their latest comment read, and when an MSISDN/account match is old.
    "related_ticket_projects": "SAC",
    "related_history_days": 90,
    "related_comment_limit": 3,
    "related_identity_max_age_days": 365,
    "temperature": 0.1,
    "rerank_temperature": 0.0,
    "llm_rerank_enabled": True,
    "semantic_cache_enabled": True,
    "semantic_cache_backend": "redis",
    "semantic_cache_threshold": 0.97,
    "semantic_cache_ttl_minutes": 60,
    "semantic_cache_max_entries": 1000,
    "retrieval_weight": 0.25,
    "llm_rerank_weight": 0.50,
    "human_feedback_weight": 0.25,
    "min_match_score": 0.70,
    # Ported 8010 Fallout-specific candidate ranking defaults.
    "error_weight": 0.65,
    "hybrid_weight": 0.10,
    "feedback_rank_weight": 0.15,
    "feedback_curate_min": 3,
    "order_match_weight": 0.05,
    "order_mismatch_penalty": 0.12,
    "publish_enabled": False,
    "dry_run": True,
    "ingest_interval_minutes": 60,
    "scan_interval_seconds": 30,
    # Retained for API compatibility with older scheduler clients.
    "scan_interval_minutes": 5,
    "langfuse_enabled": False,
    "public_base_url": "http://localhost:8010",
    "allow_mass_prune": False,
    "fallout_report_enabled": True,
    "fallout_report_suggestions_enabled": True,
    "fallout_report_time": "02:00",
    "fallout_report_timezone": "Asia/Kolkata",
}

# Operational connections are editable in the open dashboard. The database and
# session key remain startup settings for schema setup, CSRF,
# and encrypted integration settings.
CONNECTION_DEFAULTS = {
    "JIRA_BASE_URL": "", "JIRA_EMAIL": "", "JIRA_API_TOKEN": "",
    "JIRA_HISTORY_BACKEND": "rovo", "JIRA_INGEST_JQL": "",
    "JIRA_INFLOW_JQL": "", "JIRA_FEEDBACK_FIELD_ID": "",
    "JIRA_SUGGESTED_WORKAROUND_FIELD_ID": "",
    "ROVO_CLOUD_ID": "", "ROVO_EMAIL": "", "ROVO_API_TOKEN": "",
    "SALESFORCE_INSTANCE_URL": "", "SALESFORCE_ACCESS_TOKEN": "",
    "SALESFORCE_AUTH_MODE": "token", "SALESFORCE_CLI_ORG": "",
    "SALESFORCE_API_VERSION": "v64.0",
    "AZURE_OPENAI_ENDPOINT": "", "AZURE_OPENAI_API_KEY": "",
    "AZURE_OPENAI_CHAT_DEPLOYMENT": "",
    "AZURE_OPENAI_API_VERSION": "2024-10-21",
    "AZURE_RESPONSES_ENDPOINT": "", "AZURE_RESPONSES_API_KEY": "",
    "AZURE_RESPONSES_DEPLOYMENT": "", "AZURE_RESPONSES_REASONING_EFFORT": "medium",
    "CHAT_PROVIDER": "azure",
    "OPENAI_CHAT_MODEL": "gpt-6.1-terra",
    "OPENAI_CHAT_REASONING_EFFORT": "medium",
    "OPENAI_API_KEY": "",
    "EMBEDDING_MODEL": "sentence-transformers/all-MiniLM-L6-v2",
    "FEEDBACK_SECRET": "", "LANGFUSE_PUBLIC_KEY": "",
    "LANGFUSE_SECRET_KEY": "", "LANGFUSE_BASE_URL": "",
    "TLS_CA_BUNDLE": "",
    # Synapt context providers: resolved tickets and uploaded SOPs are kept apart.
    "SYNAPT_TICKET_PROVIDER_ID": "", "SYNAPT_SOP_PROVIDER_ID": "",
    "KNOWLEDGE_ROUTER_API_KEY": "",
    "SEMANTIC_CACHE_REDIS_URL": "",
    "SEMANTIC_CACHE_NAMESPACE": "falloutassist",
}
SECRET_KEYS = {"JIRA_API_TOKEN", "ROVO_API_TOKEN", "AZURE_OPENAI_API_KEY", "OPENAI_API_KEY", "AZURE_RESPONSES_API_KEY",
               "FEEDBACK_SECRET", "LANGFUSE_SECRET_KEY", "SALESFORCE_ACCESS_TOKEN",
               "SEMANTIC_CACHE_REDIS_URL", "KNOWLEDGE_ROUTER_API_KEY"}


def config_value(name: str) -> str:
    if name not in CONNECTION_DEFAULTS:
        raise KeyError(name)
    from . import storage
    stored = storage.connection_value(name)
    return stored if stored is not None else os.getenv(name, CONNECTION_DEFAULTS[name]).strip()


def required_env(name: str) -> str:
    value = config_value(name) if name in CONNECTION_DEFAULTS else os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is required")
    return value


def feedback_secret() -> str:
    return config_value("FEEDBACK_SECRET")


def session_secret() -> str:
    return required_env("SESSION_SECRET")


def budget_plan(settings: dict) -> dict:
    """Longest path through the investigation graph for these settings.

    Always-MCP mode scores relevance once (combined evidence). Local-first mode can
    score local evidence, search MCP, then score the combined evidence again. The
    required total also reserves 20 s to assess and report; drafting uses what is
    left and falls back to a no-model review draft below REVIEW_DRAFT_MIN_SECONDS.
    """
    passes = 1 if settings["rovo_mcp_always_search"] else 2
    # Automatic local search must still leave room for a typical single-review search
    # (production p95 37 s, Oct 2026), rounded up.
    local = settings["local_search_timeout_seconds"] or MIN_AUTOMATIC_LOCAL_SECONDS
    required = (local + passes * settings["routing_rerank_timeout_seconds"]
                + settings["rovo_retrieval_budget_seconds"] + 20)
    return {"relevance_passes": passes, "required_seconds": required,
            "local_search_seconds": (settings["investigation_timeout_seconds"] - required + local
                                     if not settings["local_search_timeout_seconds"] else local),
            "draft_seconds_left": settings["investigation_timeout_seconds"] - required + 20,
            "explanation": f"local search {settings['local_search_timeout_seconds'] or 'automatic (at least ' + str(local) + ')'} s + {passes} relevance "
                           f"pass(es) of {settings['routing_rerank_timeout_seconds']} s + MCP "
                           f"{settings['rovo_retrieval_budget_seconds']} s + 20 s to assess and report"}


MIN_AUTOMATIC_LOCAL_SECONDS = 40


def validated_settings(raw: dict) -> dict:
    result = {**DEFAULTS, **raw}
    if result["semantic_cache_backend"] not in {"redis", "database"}:
        raise ValueError("semantic_cache_backend must be redis or database")
    if result["synapt_mode"] not in {"off", "fallback", "always", "only"}:
        raise ValueError("synapt_mode must be off, fallback, always or only")
    if result["knowledge_writer_mode"] not in {"off", "dry_run", "push"}:
        raise ValueError("knowledge_writer_mode must be off, dry_run or push")
    for key, minimum, maximum in (
        ("retrieval_top_k", 1, 100), ("rerank_pool_k", 1, 60), ("rerank_shortlist_k", 1, 30),
        ("jira_review_top_k", 1, 20),
        ("rovo_retrieval_budget_seconds", 1, 60),
        ("local_search_timeout_seconds", 0, 120), ("local_retrieval_timeout_seconds", 1, 120),
        ("routing_rerank_timeout_seconds", 1, 90),
        ("synapt_retrieval_budget_seconds", 1, 60),
        ("knowledge_writer_interval_minutes", 0, 1440), ("knowledge_writer_window_minutes", 10, 10080),
        ("knowledge_writer_batch", 1, 500), ("synapt_ticket_ttl_days", 0, 3650),
        ("related_ticket_timeout_seconds", 1, 30), ("related_ticket_limit", 1, 20),
        ("related_history_days", 0, 730), ("related_comment_limit", 0, 10),
        ("related_identity_max_age_days", 1, 3650),
        ("investigation_timeout_seconds", 30, 300),
        ("routing_min_sources", 1, 5),
        ("feedback_curate_min", 1, 20),
        ("semantic_cache_ttl_minutes", 1, 1440), ("semantic_cache_max_entries", 1, 10000),
        ("ingest_interval_minutes", 0, 1440), ("scan_interval_seconds", 0, 86400),
        ("scan_interval_minutes", 0, 1440),
    ):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError(f"{key} must be an integer from {minimum} to {maximum}")
    if result["jira_review_top_k"] > result["retrieval_top_k"]:
        raise ValueError("jira_review_top_k cannot exceed retrieval_top_k")
    if result["rerank_pool_k"] > result["retrieval_top_k"]:
        raise ValueError("rerank_pool_k cannot exceed retrieval_top_k")
    if result["jira_review_top_k"] > result["rerank_pool_k"]:
        raise ValueError("jira_review_top_k cannot exceed rerank_pool_k")
    plan = budget_plan(result)
    if plan["required_seconds"] > result["investigation_timeout_seconds"]:
        raise ValueError(f"investigation_timeout_seconds must be at least {plan['required_seconds']}: "
                         + plan["explanation"])
    # Saved settings from before rerank_shortlist_k existed must stay valid, so the
    # shortlist is clamped to the pool rather than rejected.
    result["rerank_shortlist_k"] = max(result["jira_review_top_k"],
                                       min(result["rerank_shortlist_k"], result["rerank_pool_k"]))
    for key in ("temperature", "rerank_temperature", "min_match_score",
                "retrieval_weight", "llm_rerank_weight", "human_feedback_weight",
                "routing_min_llm_relevance", "error_weight", "hybrid_weight",
                "feedback_rank_weight", "order_match_weight", "order_mismatch_penalty"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
    if 0 < result["scan_interval_seconds"] < 30:
        raise ValueError("scan_interval_seconds must be 0 or an integer from 30 to 86400")
    threshold = result["semantic_cache_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.90 <= threshold <= 1:
        raise ValueError("semantic_cache_threshold must be between 0.90 and 1")
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    import re
    if not isinstance(result["fallout_report_time"], str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", result["fallout_report_time"]):
        raise ValueError("fallout_report_time must use HH:MM in 24-hour time")
    try:
        ZoneInfo(result["fallout_report_timezone"])
    except (ZoneInfoNotFoundError, TypeError, ValueError) as exc:
        raise ValueError("fallout_report_timezone must be a valid IANA timezone") from exc
    for key in ("publish_enabled", "dry_run", "langfuse_enabled", "llm_rerank_enabled", "allow_mass_prune", "semantic_cache_enabled", "rovo_mcp_always_search", "related_ticket_lookup_enabled", "fallout_report_enabled", "fallout_report_suggestions_enabled"):
        if not isinstance(result[key], bool):
            raise ValueError(f"{key} must be true or false")
    projects = result["related_ticket_projects"]
    if not isinstance(projects, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]{1,19}(?:\s*,\s*[A-Z][A-Z0-9_]{1,19}){0,4}", projects.strip()):
        raise ValueError("related_ticket_projects must be one to five Jira project keys separated by commas")
    url = result["public_base_url"]
    if not isinstance(url, str) or not url.startswith(("http://", "https://")) or len(url) > 300:
        raise ValueError("public_base_url must be an http(s) URL")
    return {key: result[key] for key in DEFAULTS}
