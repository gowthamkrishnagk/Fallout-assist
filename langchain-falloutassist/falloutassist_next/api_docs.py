"""Swagger descriptions and schemas for the existing dashboard/service API."""
from fastapi.openapi.utils import get_openapi

from .config import DEFAULTS, CONNECTION_DEFAULTS, SECRET_KEYS


TAGS = [
    {"name": "Main APIs", "description": "Request a workaround, submit/poll agent jobs, or run an explicitly requested new-ticket scan."},
    {"name": "Ingestion APIs", "description": "Other important APIs: stored Jira totals, new/updated ingestion counts, history refresh/rebuild and JQL previews."},
    {"name": "Configuration APIs", "description": "Other important APIs: all retrieval, top-K, reranking, cache, scheduler, publishing and connection settings."},
    {"name": "Documents and SOP APIs", "description": "SOP uploads convert to OKF Markdown, maintain procedures/index.md and log.md, and index eligible content. Inspect originals, download Markdown/navigation, retry indexing or remove documents."},
    {"name": "Operations APIs", "description": "Read-only monitoring: investigation volume and tiers, source health and latency from retrieval_route events, derived alerts, traces, feedback trends and retrieval evaluation reports."},
    {"name": "Supporting APIs", "description": "Evidence, saved reviews, workarounds, rules, feedback, audit and browser session support."},
]


def _object(properties=None, required=None, **extra):
    return {"type": "object", "properties": properties or {},
            **({"required": required} if required else {}), **extra}


def _schemas():
    settings = {}
    descriptions = {
        "retrieval_weight": "Legacy compatibility setting; ordering uses the domain rank.",
        "llm_rerank_weight": "Legacy compatibility setting; AI relevance participates in evidence checks.",
        "human_feedback_weight": "Legacy compatibility setting; feedback_rank_weight controls the bounded ranking adjustment.",
        "retrieval_top_k": "Cheap first-pass candidates per retrieval source, after outcome-only notes are set aside. Either source can return fewer; MCP discovery is capped at 30.",
        "rerank_pool_k": "Combined, deduplicated eligible pool after local/MCP rank fusion; half is reserved for local candidates. Must not exceed retrieval_top_k.",
        "rerank_shortlist_k": "Candidates whose relevance the AI scores; the rest keep deterministic order and stay unverified. Clamped to [jira_review_top_k, rerank_pool_k].",
        "jira_review_top_k": "Sources used for drafting and cited; one repeated procedure takes at most two. Must not exceed rerank_pool_k.",
        "local_search_timeout_seconds": "0 (default) lets local search use the remaining investigation budget, as before; a positive value is a fixed limit. Measured p95 about 37 s for one review, slower under concurrent reviews.",
        "local_retrieval_timeout_seconds": "Deprecated and ignored; accepted so older saved settings stay valid. Use local_search_timeout_seconds.",
        "routing_rerank_timeout_seconds": "Stage limit for AI relevance scoring including at most one retry. A timeout keeps the ranked history, marked unverified.",
        "investigation_timeout_seconds": "Overall budget; must be at least local_search_timeout_seconds + rovo_retrieval_budget_seconds + routing_rerank_timeout_seconds (x2 when rovo_mcp_always_search is false) + 20 s.",
        "rovo_mcp_always_search": "Default true: local top K plus MCP top K, then one combined rerank. False restores local-first MCP fallback.",
        "synapt_mode": "How Synapt is used (needs SYNAPT_* credentials): off; fallback (default) searches Synapt only when local + Rovo evidence is insufficient; always searches it alongside Rovo MCP; only skips local and Rovo and searches Synapt alone, running local search as a safety net when Synapt is unavailable or finds nothing. Synapt keys pass the same-failure check and are re-read from Jira.",
        "synapt_retrieval_budget_seconds": "Maximum wait for Synapt search plus Jira evidence fetch (1-60 seconds). A timeout keeps the other sources' evidence.",
        "routing_min_sources": "Applicable, actionable, traceable sources needed to stop investigation fallback.",
        "routing_min_llm_relevance": "Real AI relevance threshold used with applicability and evidence checks, not a success probability.",
        "related_ticket_lookup_enabled": "Read-only Jira lookup of accessible open SAC tickets sharing exact MSISDN, account or order references. These records provide context, not resolution evidence.",
        "related_ticket_timeout_seconds": "Maximum wait for the live related-ticket lookup, which runs alongside historical retrieval.",
        "related_ticket_limit": "Maximum related tickets shown per group (open, history, cancelled). Bounded search results are not a complete population count.",
        "related_ticket_projects": "Comma-separated Jira project keys searched for related work (default SAC). Broaden only deliberately.",
        "related_history_days": "Window of resolved/closed related tickets (days since update) shown as history; cancelled tickets are listed separately and never treated as repair evidence.",
        "related_comment_limit": "How many of the strongest related tickets (same order or MSISDN; never account-only) get their latest human comment read.",
        "related_identity_max_age_days": "An MSISDN or account match older than this is flagged: the number or account may now belong to a different customer or order.",
        "error_weight": "8010-compatible lexical balance when both failure fields exist: error weight; failed-step weight is the remainder. If only one field exists, it gets 100%.",
        "hybrid_weight": "Maximum bounded BM25 keyword rank boost, matching the 8010 hybrid-ranking rule.",
        "feedback_rank_weight": "Maximum bounded per-failure human-feedback ranking adjustment, using tanh(net votes / 2).",
        "feedback_curate_min": "Per-failure net positive votes needed to pin a repeatedly confirmed workaround above the match threshold.",
        "order_match_weight": "8010-compatible boost for an explicit matching Order Type; Order Reason uses 60% of this value.",
        "order_mismatch_penalty": "8010-compatible penalty for an explicit conflicting Order Type; Order Reason uses 60% of this value.",
        "ingest_interval_minutes": "History refresh interval in minutes. Zero disables automatic ingestion.",
        "scan_interval_seconds": "New-ticket scan interval in seconds. Zero disables automatic scans; enabled schedules require at least 30 seconds.",
        "scan_interval_minutes": "Deprecated compatibility setting. New clients should use scan_interval_seconds.",
        "publish_enabled": "Allows explicitly requested Jira posting during dashboard reviews and scans only when dry_run is false and evidence/review checks pass.",
        "dry_run": "True prevents posting during progressive reviews and scans. Synchronous previews and knowledge jobs never post.",
    }
    for key, value in DEFAULTS.items():
        kind = "boolean" if isinstance(value, bool) else "integer" if isinstance(value, int) else "number" if isinstance(value, float) else "string"
        settings[key] = {"type": kind, "default": value, "description": descriptions.get(key, key.replace('_', ' ').capitalize())}
    source = _object({"key": {"type": "string"}, "url": {"type": "string"},
                      "origins": {"type": "array", "items": {"type": "string"}},
                      "error_source": _object({"kind": {"type": "string"}, "field_id": {"type": "string"},
                          "comment_id": {"type": "string"}, "observed_at": {"type": "string"}}),
                      "knowledge_format": {"type": "string"}, "document_type": {"type": "string"},
                      "document_version": {"type": "string"}, "lifecycle_status": {"type": "string"},
                      "provenance": {"type": "array", "items": _object()}})
    draft = _object({"decline": {"type": "boolean"}, "reason": {"type": "string"},
        "steps": {"type": "array", "items": _object({"text": {"type": "string"},
            "source_key": {"type": "string"}, "source_excerpt": {"type": "string"},
            "supporting_sources": {"type": "array", "items": _object({
                "source_key": {"type": "string"}, "source_excerpt": {"type": "string"}})}})}})
    route = _object({"stage": {"type": "string"}, "status": {"type": "string"},
        "reason": {"type": "string"}, "elapsed_ms": {"type": "integer"},
        "candidate_count": {"type": "integer"}, "requested_top_k": {"type": "integer"}})
    assessment = _object({
        "outcome": {"type": "string", "enum": ["supported_suggestion", "conditional_suggestion", "no_matches",
                    "weak_or_incompatible_evidence", "validation_incomplete", "dependency_unavailable", "drafting_failed"],
                    "description": "validation_incomplete and dependency_unavailable are technical failures, never evidence that no workaround exists."},
        "headline": {"type": "string"},
        "retrieval_similarity": {"type": ["number", "null"], "description": "Failed-step/error text similarity of the top source. Not a probability of success."},
        "evidence_strength": _object({"tier": {"type": "string"}, "evidence_class": {"type": "string",
            "description": "actionable, conditional_action, human_adopted, outcome_only, generated or insufficient"},
            "confidence_label": {"type": "string"}}),
        "applicability": {"type": "string", "enum": ["applicable", "conditional", "incompatible", "unknown"]},
        "conditions": {"type": "array", "items": {"type": "string"}, "description": "Checks recorded by the cited source's diagnosis, e.g. confirm the order is incorrect."},
        "missing_context": {"type": "array", "items": {"type": "string"}},
        "validation": _object({"relevance": {"type": "string"}, "draft_support": {"type": "string"}, "searches": {"type": "object"}}),
        "human_review_required": {"type": "boolean"},
        "review_reasons": {"type": "array", "items": {"type": "string"}},
        "procedure_agreement": {"type": "string", "description": "equivalent, compatible_extra_detail, alternatives, contradictory or insufficient"},
        "procedure_options": {"type": "array", "items": _object({"label": {"type": "string"},
            "source_keys": {"type": "array", "items": {"type": "string"}}, "reference_source": {"type": "string"},
            "first_action": {"type": "string"}})},
        "sources": {"type": "array", "items": _object({"key": {"type": "string"}, "url": {"type": "string"},
            "resolution_comment_id": {"type": "string"}, "attribution": {"type": "string"},
            "resolution_at": {"type": "string"}, "evidence_class": {"type": "string"},
            "conditions": {"type": "array", "items": {"type": "string"}}, "error_comment_id": {"type": "string"},
            "origins": {"type": "array", "items": {"type": "string"}}})},
        "observed_context": {"type": "array", "items": _object(), "description": "Outcome-only or generated notes kept as context; never used as a fix."},
        "route": {"type": "array", "items": route}},
        description="Retrieval similarity, evidence strength, applicability, validation and review requirement, kept separate.")
    strings = {"type": "array", "items": {"type": "string"}}
    reference = _object({"source_id": {"type": "string"}, "excerpt": {"type": "string",
        "description": "Exact text from the cited source that supports this step."}})
    risk = _object({"kind": {"type": "string", "enum": ["destructive", "destructive_step", "workflow_bypass"],
        "description": "By meaning: the action itself destroys, it re-runs a step that does, or it completes a step without running it."},
        "text": {"type": "string"}})
    proc_step = _object({"id": {"type": "string"}, "order": {"type": "integer"},
        "kind": {"type": "string", "enum": ["action", "verification"]},
        "instruction": {"type": "string", "description": "Imperative instruction rewritten from the cited evidence; validated, never executed."},
        "condition": {"type": "string", "description": "Only perform the step when this source-recorded condition holds."},
        "source_refs": {"type": "array", "items": reference}, "risks": {"type": "array", "items": risk},
        "validation": {"type": "string", "enum": ["supported", "rejected"]}, "issues": strings})
    related_ticket = _object({"key": {"type": "string"}, "url": {"type": "string"}, "status": {"type": "string"},
        "role": {"type": "string", "enum": ["related_open_ticket", "related_historical_ticket"]},
        "relationship": {"type": "string", "enum": ["same_order", "same_service", "same_account"],
                         "description": "Order references are strongest; an MSISDN identifies a service, which can be reassigned; an account can hold unrelated orders."},
        "relationship_label": {"type": "string"}, "matched_on": strings, "differs_on": strings,
        "updated_at": {"type": "string"}, "linked_to_current": strings, "same_failed_step": {"type": "boolean"},
        "may_be_stale": {"type": "boolean"}, "stale_reason": {"type": "string"},
        "observation": _object({"comment_id": {"type": "string"}, "author": {"type": "string"},
            "created_at": {"type": "string"}, "excerpt": {"type": "string"}, "may_be_superseded": {"type": "boolean"}})})
    procedure = _object({
        "version": {"type": "string"}, "validator": {"type": "string"},
        "validation_status": {"type": "string", "enum": ["validated", "declined", "validation_failed", "not_validated"],
            "description": "not_validated: synthesis or validation did not run or finish (see failure); historical_evidence is shown instead of steps."},
        "failure": {"type": "string", "description": "timeout, unavailable, error, review_path or no_sources when not validated."},
        "summary": {"type": "string"},
        "known_facts": {"type": "array", "items": _object({"name": {"type": "string"}, "label": {"type": "string"},
            "value": {"type": "string"}, "role": {"type": "string", "const": "current_ticket_fact"}})},
        "missing_context": strings, "context_conflicts": {"type": "array", "items": {}},
        "related": _object({"status": {"type": "string"}, "open": {"type": "array", "items": related_ticket},
            "history": {"type": "array", "items": related_ticket}, "cancelled": {"type": "array", "items": related_ticket},
            "report": {"type": "object", "description": "Scope, checked counts, truncation, retrieval time and errors. No match means no accessible match in this scope."}},
            description="Other work on the same order/service/account. Context only; never a supporting source."),
        "relevant_history": {"type": "array", "items": _object({"source_id": {"type": "string"}, "url": {"type": "string"},
            "role": {"type": "string", "enum": ["historical_corrective_action", "applicable_sop", "reported_outcome"]},
            "origins": strings, "failure_relation": {"type": "string"}, "evidence_class": {"type": "string"},
            "independent": {"type": "boolean"}, "resolution_at": {"type": "string"}, "comment_id": {"type": "string"},
            "excerpt": {"type": "string"}, "cited": {"type": "boolean"}})},
        "applicability": strings, "prerequisites": strings,
        "procedure_options": {"type": "array", "items": _object({"id": {"type": "string"}, "label": {"type": "string"},
            "applies_when": {"type": "string"}, "steps": {"type": "array", "items": proc_step},
            "source_ids": strings, "prerequisites": strings, "origins": strings,
            "validation": {"type": "string"}, "issues": strings})},
        "verification": {"type": "array", "items": proc_step},
        "clarifications": {**strings, "description": "Questions a person must answer before choosing or acting."},
        "gaps": {**strings, "description": "What the sources do not document; never filled in by the model."},
        "warnings": strings, "risks": {"type": "array", "items": risk},
        "rejected_options": {"type": "array", "items": _object({"id": {"type": "string"}, "label": {"type": "string"}, "issues": strings})},
        "historical_evidence": {"type": "array", "items": _object(),
            "description": "Labelled past observations when no procedure was validated; never instructions."},
        "review_required": {"type": "boolean"}, "excluded_sources": {"type": "array", "items": _object()},
        "sources": {"type": "array", "items": _object()}, "latency_ms": {"type": "object"},
        "decline_reason": {"type": "string"}},
        description="Structured suggested procedure. The Jira comment and dashboard render this same object. "
                    "It supplies knowledge only: nothing here executes a remedy.")
    proposal = _object({"status": {"type": "string"}, "confidence": {"type": "string", "enum": ["", "low", "medium", "high"]},
        "procedure": procedure,
        "review_required": {"type": "boolean", "description": "If true, the consuming service must obtain human review before acting."},
        "reasoning": {"type": "array", "items": {"type": "string"}},
        "final_suggestion": draft, "assessment": assessment, "source_keys": {"type": "array", "items": {"type": "string"}},
        "source_details": {"type": "array", "items": source}, "retrieval_route": {"type": "array", "items": route}})
    package = _object({"schema_version": {"type": "string"}, "package_id": {"type": "string"},
        "generated_at": {"type": "string"}, "issue": {"type": "object"},
        "status": {"type": "string", "enum": ["ready", "failed"]},
        "proposals": _object({"falloutassist": proposal}),
        "execution_guidance": _object({"may_execute": {"type": "boolean", "const": False},
            "required_checks": {"type": "array", "items": {"type": "string"}}, "note": {"type": "string"}})})
    run = _object({name: {"type": "integer", "minimum": 0} for name in (
        "fetched", "indexed", "changed_documents", "new_documents", "updated_documents", "removed_documents", "skipped")})
    run["properties"].update(ok={"type": "boolean"}, busy={"type": "boolean"},
        full_rebuild={"type": "boolean"}, created_at={"type": "string"}, quality_counts={"type": "object"})
    return {
        "FalloutAssistSettings": _object(settings, description="All runtime settings. PUT accepts a partial object. Weights must sum to 1 and drafting/pool K must fit retrieval K.", additionalProperties=False),
        "FalloutAssistConnectionsUpdate": _object({key: {"type": "string",
            **({"writeOnly": True, "format": "password"} if key in SECRET_KEYS else {}),
            "description": ("Legacy single FalloutAssist key; prefer POST /api/falloutassist-api-keys to create named keys." if key == "KNOWLEDGE_ROUTER_API_KEY" else
                            "Secret: omit to preserve; empty string clears it." if key in SECRET_KEYS else key.replace('_', ' ').capitalize())}
            for key in CONNECTION_DEFAULTS}, additionalProperties=False),
        "FalloutAssistConnections": _object({"values": {"type": "object", "description": "Non-secret connection configuration."},
            "secrets": {"type": "object", "additionalProperties": {"type": "boolean"}, "description": "Whether each secret is configured. Secret values are never returned."}}),
        "FalloutAssistJobRequest": _object({"issue_key": {"type": "string", "examples": ["SAC-12345"]}}, ["issue_key"]),
        "FalloutAssistJobAccepted": _object({"job_id": {"type": "string"}, "issue_key": {"type": "string"},
            "status": {"type": "string", "enum": ["queued", "running"]}, "deduplicated": {"type": "boolean"},
            "status_url": {"type": "string", "description": "Poll this relative URL with the same Bearer key."}}),
        "FalloutAssistJobStatus": _object({"job_id": {"type": "string"}, "issue_key": {"type": "string"},
            "status": {"type": "string", "enum": ["queued", "running", "ready", "partial", "failed"]},
            "progress": {"type": ["object", "null"]}, "created_at": {"type": "string"},
            "updated_at": {"type": "string"}, "result": {"anyOf": [package, {"type": "null"}]},
            "error": {"type": ["string", "null"]}}),
        "FalloutAssistPreviewRequest": _object({"issue_key": {"type": "string"},
            "local_only": {"type": "boolean", "default": False}}, ["issue_key"]),
        "FalloutAssistProgressiveRequest": _object({"issue_key": {"type": "string"},
            "publish": {"type": "boolean", "default": False,
                        "description": "When true, publish the FalloutAssist result when the review finishes. Saved publishing settings must also allow posting."}}, ["issue_key"]),
        "FalloutAssistPreview": _object({"issue_key": {"type": "string"},
            "assessment": assessment,
            "procedure": procedure,
            "latency_ms": {"type": "object", "description": "Milliseconds by retrieval stage, related-ticket lookup, synthesis and validation."},
            "related_open_tickets": {"type": "object", "description": "Exact-reference lookup: open tickets (tickets), resolved history and cancelled tickets in the configured window and project scope, with match strength, attributed observations and errors; never treated as corrective procedures."},
            "context_summary": {"type": "object"},
            "tier": {"type": "string", "enum": ["low", "medium", "high"]},
            "review_required": {"type": "boolean"}, "status": {"type": "string"},
            "reasons": {"type": "array", "items": {"type": "string"}},
            "comment_body": {"type": "string", "description": "Preview text only; no Jira comment was posted."},
            "source_keys": {"type": "array", "items": {"type": "string"}},
            "source_details": {"type": "array", "items": source},
            "retrieval_route": {"type": "array", "items": route},
            "supervisor_result": _object({"draft": draft, "confidence": {"type": "string"}})}),
        "FalloutAssistIngestRequest": _object({"full": {"type": "boolean", "default": False,
            "description": "False performs incremental refresh; true rebuilds vectors. Both use the saved authoritative history JQL."}}),
        "FalloutAssistIngestResult": run,
        "FalloutAssistIngestionStatus": _object({"running": {"type": "boolean"},
            "state": _object({"state": {"type": "string", "enum": ["idle", "running", "waiting_for_lease",
                                                                "stale_recoverable", "failed", "completed"]},
                              "lease": _object({"state": {"type": "string"}, "owner": {"type": "string"},
                                                "acquired_at": {"type": "string"}, "renewed_at": {"type": "string"},
                                                "last_progress_at": {"type": "string"}, "expires_at": {"type": "string"}}),
                              "last_run": {"type": "object"}},
                             description="A lease is renewed every minute while a run makes progress and expires 5 minutes after the last renewal; a stalled run becomes recoverable."),
            "totals": _object({key: {"type": "integer"} for key in ("stored", "searchable", "excluded")}),
            "last_completed_run": {"anyOf": [run, {"type": "null"}], "description": "Latest successful run. Older runs may lack new/updated/removed counts; missing does not mean zero."},
            "configuration": _object({"history_jql": {"type": "string"}, "inflow_jql": {"type": "string"},
                                      "settings": {"$ref": "#/components/schemas/FalloutAssistSettings"}})}),
        "FalloutAssistJqlPreviewRequest": _object({"kind": {"type": "string", "enum": ["history", "inflow"]},
                                                   "jql": {"type": "string", "maxLength": 4000}}, ["kind", "jql"]),
        "FalloutAssistApiKeyCreate": _object({"name": {"type": "string", "minLength": 1,
            "maxLength": 64, "pattern": "^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$"}}, ["name"]),
        "FalloutAssistApiKeyRecord": _object({"id": {"type": "string"}, "name": {"type": "string"},
            "prefix": {"type": "string"}, "created_at": {"type": "string"},
            "last_used_at": {"type": ["string", "null"]}, "revoked_at": {"type": ["string", "null"]},
            "active": {"type": "boolean"}}),
        "FalloutAssistApiKeyCreated": _object({"key": {"type": "string", "writeOnly": True,
            "description": "Plaintext key returned once at creation."},
            "record": {"$ref": "#/components/schemas/FalloutAssistApiKeyRecord"}}),
        "FalloutAssistApiKeyList": _object({"created_count": {"type": "integer"},
            "active_count": {"type": "integer"}, "keys": {"type": "array",
            "items": {"$ref": "#/components/schemas/FalloutAssistApiKeyRecord"}}}),
        "FalloutAssistApiKeyRevoked": _object({"ok": {"type": "boolean"}}),
        "FalloutAssistProgressiveReview": _object({
            "id": {"type": "string"}, "issue_key": {"type": "string"},
            "status": {"type": "string"}, "review_status": {"type": "string"},
            "comment_status": {"type": "string"}, "publish_requested": {"type": "boolean"},
            "result": {"type": "object", "additionalProperties": True},
            "created_at": {"type": "string"}, "updated_at": {"type": "string"}}),
    }


OPERATIONS = {
    ("/api/preview", "post"): ("Preview a workaround", "Runs the configured retrieval graph and final evidence gate. Never posts a Jira comment.", "FalloutAssistPreviewRequest", "FalloutAssistPreview", {"issue_key": "SAC-12345"}),
    ("/api/progressive-reviews", "post"): ("Queue a FalloutAssist ticket review", "Runs the configured local/MCP retrieval graph in a durable background worker. Poll the returned id. By default this is read-only; publish=true requests posting once the evidence gate completes, subject to saved publishing settings.", "FalloutAssistProgressiveRequest", "FalloutAssistProgressiveReview", {"issue_key": "SAC-12345", "publish": False}),
    ("/api/progressive-reviews", "get"): ("Find a progressive review for an investigation", "Returns the background review associated with the ticket and saved investigation, or null when none exists.", None, None, None),
    ("/api/progressive-reviews/{job_id}", "get"): ("Poll a FalloutAssist ticket review", "Returns the review status and completed result, including source IDs, routing decisions and the human review requirement.", None, "FalloutAssistProgressiveReview", None),
    ("/api/knowledge/jobs", "post"): ("Submit a FalloutAssist agent job", "Returns immediately. The job supplies one FalloutAssist proposal with local/MCP citations and routing details; it never executes fixes or posts comments. Queue capacity errors return 429 with Retry-After.", "FalloutAssistJobRequest", "FalloutAssistJobAccepted", {"issue_key": "SAC-12345"}),
    ("/api/knowledge/jobs/{job_id}", "get"): ("Poll a FalloutAssist agent job", "Poll every 2–5 seconds with a bounded client deadline. Inspect the FalloutAssist proposal's review_required and execution_guidance; ready never means approved for execution.", None, "FalloutAssistJobStatus", None),
    ("/api/ingestion/status", "get"): ("Get ingestion totals and latest-run changes", "Stored/searchable/excluded Jira totals exclude SOP passages. Latest completed run reports new, content-updated, removed and skipped tickets. Older records can omit the new counters.", None, "FalloutAssistIngestionStatus", None),
    ("/api/ingest", "post"): ("Refresh or rebuild Jira history", "Synchronous: can take minutes. full=false refreshes incrementally; full=true rebuilds vectors and restores uploaded-document indexing. Uses saved history JQL; existing mass-prune safeguards apply. A concurrent ingest returns 200 with ok=false,busy=true. Does not post Jira comments.", "FalloutAssistIngestRequest", "FalloutAssistIngestResult", {"full": False}),
    ("/api/settings", "get"): ("Get all runtime configuration", "All top-K, relevance, time-budget, cache, scheduler and publishing values.", None, "FalloutAssistSettings", None),
    ("/api/settings", "put"): ("Update runtime configuration", "Partial update; unspecified values stay unchanged. Weights must sum to 1; jira_review_top_k <= rerank_pool_k <= retrieval_top_k. History refresh uses minutes; new-ticket review uses seconds (minimum 30); zero disables either task. Changes apply to subsequent work.", "FalloutAssistSettings", "FalloutAssistSettings", {"retrieval_top_k": 20, "rerank_pool_k": 20, "jira_review_top_k": 5, "rovo_mcp_always_search": True, "scan_interval_seconds": 30}),
    ("/api/connections", "get"): ("Get connections and saved JQL", "Returns non-secret values and configured-secret flags. It never returns saved API keys, tokens or passwords.", None, "FalloutAssistConnections", None),
    ("/api/connections", "put"): ("Update connections or JQL", "Partial update. Omit secrets to preserve them; an empty secret clears it. Named FalloutAssist API keys are managed through /api/falloutassist-api-keys. History/inflow JQL is saved here, not in runtime settings.", "FalloutAssistConnectionsUpdate", "FalloutAssistConnections", {"JIRA_INGEST_JQL": "project = SAC AND status in (Resolved, Closed) ORDER BY updated DESC"}),
    ("/api/connections/test-jql", "post"): ("Preview a JQL filter without saving", "Read-only Jira query preview. Does not start ingestion or change the saved JQL.", "FalloutAssistJqlPreviewRequest", None, {"kind": "history", "jql": "project = SAC AND status in (Resolved, Closed) ORDER BY updated DESC"}),
    ("/api/falloutassist-api-keys", "get"): ("List FalloutAssist API key records", "Returns created and active counts plus each key's name, prefix, creation time, last use and revocation status. Key values and verifiers are never returned.", None, "FalloutAssistApiKeyList", None),
    ("/api/falloutassist-api-keys", "post"): ("Create a named FalloutAssist API key", "Creates and saves a key immediately. The plaintext key is returned once for copying; only its verifier and metadata are stored. It remains active until revoked.", "FalloutAssistApiKeyCreate", "FalloutAssistApiKeyCreated", {"name": "Deep Agent"}),
    ("/api/falloutassist-api-keys/{key_id}", "delete"): ("Revoke a FalloutAssist API key", "Revokes the named key immediately while retaining its metadata in the key list.", None, "FalloutAssistApiKeyRevoked", None),
    ("/api/scan", "post"): ("Review new tickets now", "Queues FalloutAssist reviews using local history and optional MCP retrieval. When publishing is enabled, each completed review posts or updates its suggestion comment. Use previews or knowledge jobs for read-only integration.", None, None, None),
}


def _tag(path):
    if path.startswith('/api/fallout-reports'):
        return 'Ingestion APIs'
    if path.startswith('/api/knowledge/jobs') or path.startswith('/api/progressive-reviews') or path in {'/api/preview', '/api/scan'}:
        return 'Main APIs'
    if path in {'/api/dashboard', '/api/ingest', '/api/ingestion/status', '/api/connections/test-jql'}:
        return 'Ingestion APIs'
    if path in {'/api/settings', '/api/connections', '/api/semantic-cache/clear'}:
        return 'Configuration APIs'
    if path.startswith('/api/falloutassist-api-keys'):
        return 'Configuration APIs'
    if path.startswith('/api/documents'):
        return 'Documents and SOP APIs'
    if path.startswith('/api/ops/'):
        return 'Operations APIs'
    return 'Supporting APIs'


def configure_api_docs(app):
    """Document actual routes without changing runtime request/response contracts."""
    def openapi():
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(title='FalloutAssist API', version='1.0.0', routes=app.routes, tags=TAGS,
                    description='FalloutAssist workaround and management APIs. Under Configurations → FalloutAssist API, name and generate a key, then copy it once. In Swagger Authorize, enter the key alone. Service requests send Authorization: Bearer <key>. Browser dashboard access remains open in this deployment; browser mutations require a session CSRF token. The service key authorizes management operations as well as agent jobs. Current deployment TLS trust is configured separately in each API client.')
        components = schema.setdefault('components', {})
        schema['servers'] = [{'url': '/', 'description': 'The current FalloutAssist deployment origin.'}]
        components.setdefault('schemas', {}).update(_schemas())
        components.setdefault('securitySchemes', {}).update({
            'FalloutAssistApiKey': {'type': 'http', 'scheme': 'bearer',
                'description': 'FalloutAssist API key. Enter only the generated key, without the Bearer prefix.'},
            'BrowserCSRF': {'type': 'apiKey', 'in': 'header', 'name': 'X-CSRF-Token',
                'description': 'Dashboard-only alternative: call /api/session in the same browser, then use its CSRF token and session cookie.'}})
        for path, methods in schema['paths'].items():
            for method, operation in methods.items():
                if method not in {'get', 'post', 'put', 'patch', 'delete'}:
                    continue
                operation['tags'] = [_tag(path)]
                if path.startswith('/api/knowledge/jobs'):
                    operation['security'] = [{'FalloutAssistApiKey': []}]
                elif path.startswith('/api/') and path != '/api/session':
                    operation['security'] = ([{}, {'FalloutAssistApiKey': []}] if method == 'get' else
                                             [{'FalloutAssistApiKey': []}, {'BrowserCSRF': []}])
                details = OPERATIONS.get((path, method))
                if details:
                    summary, description, request, response, example = details
                    operation.update(summary=summary, description=description)
                    if request:
                        content = {'schema': {'$ref': '#/components/schemas/' + request}}
                        if example is not None:
                            content['example'] = example
                        operation['requestBody'] = {'required': True, 'content': {'application/json': content}}
                    if response:
                        code = ('202' if (path, method) in {('/api/knowledge/jobs', 'post'), ('/api/progressive-reviews', 'post')} else
                                '201' if (path, method) == ('/api/falloutassist-api-keys', 'post') else '200')
                        operation['responses'][code] = {'description': ('Accepted; poll the returned id' if path == '/api/progressive-reviews' else 'Accepted; poll status_url') if code == '202' else 'Created; plaintext key is returned once' if code == '201' else 'Successful response',
                            'content': {'application/json': {'schema': {'$ref': '#/components/schemas/' + response}}}}
                if path.startswith('/api/') and path != '/api/session':
                    for code, message in {'400': 'Invalid configuration, issue key or operation input.',
                                          '401': 'Missing required key, or a supplied API key is invalid.',
                                          '403': 'Browser mutation is missing a valid session CSRF token.'}.items():
                        if (method == 'get' and code in {'400', '403'}) or (path.startswith('/api/knowledge/jobs') and code == '403'):
                            continue
                        operation['responses'].setdefault(code, {'description': message})
                if path == '/api/knowledge/jobs' and method == 'post':
                    operation['responses']['429'] = {'description': 'Job queue full. Retry later.',
                        'headers': {'Retry-After': {'schema': {'type': 'string'}, 'description': 'Suggested retry delay in seconds.'}}}
                if path == '/api/knowledge/jobs/{job_id}':
                    operation['responses']['404'] = {'description': 'Unknown or invalid job ID.'}
        app.openapi_schema = schema
        return schema
    app.openapi = openapi
