"""Jira-first LangGraph investigation, quality gate, and audited publisher."""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from datetime import datetime, timezone
from copy import deepcopy
from functools import partial
from time import monotonic
from typing import Annotated, TypedDict
from urllib.parse import urlsplit

from itsdangerous import URLSafeSerializer
from langchain.agents import create_agent
from langgraph.graph import END, START, StateGraph

from . import procedure, storage
from .agent import DraftResponse, PROMPT_VERSION, _scrub, chat_model, explain_fix, ticket_context_lines
from .execution import remaining
from .config import feedback_secret, config_value
from .plugins import JiraPlugin, registry
from .quality import (preserve_supporting_sources, prioritize_candidates,
                      proposal_quality, source_quality, assess_routing_evidence,
                      draft_support_reasons, resolution_evidence,
                      routing_source_quality, same_failure, PIPELINE_VERSION, _failure_text,
                      instruction_view, distinct_procedures, failure_relation, PROCEDURE_VALIDATOR)
from .history import field, parse_failure, sop_candidates
from .domain_ranking import candidate_order, rank_candidate
from . import prompt_log, retrieval_routing as routing
from .reranker import rerank_candidates
from .specialist_registry import specialist_registry

TIER_STYLES = {
    "high": {"icon": "🟢", "label": "High", "border": "#36B37E", "title": "#E3FCEF"},
    "medium": {"icon": "🟡", "label": "Medium", "border": "#FFAB00", "title": "#FFF7D6"},
    "low": {"icon": "🔴", "label": "Low", "border": "#DE350B", "title": "#FFEBE6"},
}
_WIKI_SPECIAL = re.compile(r"([\\\[\]{}|])")


def _wiki(text: str) -> str:
    """Escape Jira wiki markup characters in untrusted or technical text."""
    return _WIKI_SPECIAL.sub(r"\\\1", str(text or ""))


def _source_label(candidate: dict | None, key: str) -> str:
    """Readers see an SOP's title, not its internal passage key."""
    if (candidate or {}).get("type") == "doc" and candidate.get("summary"):
        return "SOP: " + " ".join(str(candidate["summary"]).split())[:100]
    return key


def _wiki_link(key: str, url: str) -> str:
    try:
        parsed = urlsplit(url or "")
        valid = parsed.scheme in {"http", "https"} and bool(parsed.hostname)
    except ValueError:
        valid = False
    label = re.sub(r"[\[\]|{}]", "", str(key or "")) or "source"
    if valid and not re.search(r"[\[\]|{}\s]", url):
        return f"[{label}|{url}]"
    return _wiki(key)


def _panel(title: str, style: dict) -> str:
    return (f"{{panel:title={title}|borderStyle=solid|borderColor={style['border']}|"
            f"titleBGColor={style['title']}|bgColor=#FFFFFF}}")


def _step_lines(text: str) -> list[str]:
    """One numbered line per action; "a; b" in a resolution field are separate actions."""
    parts = [" ".join(part.split()) for line in text.splitlines() for part in line.split(";")]
    return [_wiki(part) for part in parts if part]


def _merge_specialist_findings(left: dict, right: dict) -> dict:
    return {**(left or {}), **(right or {})}




class InvestigationState(TypedDict, total=False):
    id: str
    issue_key: str
    actor: str
    publish_requested: bool
    local_only: bool
    recheck_publish_settings: bool
    settings: dict
    issue: dict
    history: dict
    rule: dict | None
    candidates: list[dict]
    rerank: list[dict]
    source_tiers: dict[str, str]
    draft: dict
    trace_id: str | None
    rerank_trace_id: str | None
    tier: str
    reasons: list[str]
    comment_body: str
    status: str
    comment_id: str
    selected_systems: list[str]
    specialist_findings: Annotated[dict[str, dict], _merge_specialist_findings]
    supervisor_summary: str
    branch_drafts: dict
    branch_agreement: str
    supervisor_result: dict
    deadline: float
    routing_applied: bool
    retrieval_route: list[dict]
    retrieval_phase: str
    routing_assessment: dict
    search_status: dict
    rerank_status: str
    assessment: dict
    pool_candidates: list[dict]
    excluded_sources: list[str]
    remote_history: dict
    review_required: bool
    issue_load_status: str
    allow_rovo: bool
    related_tickets: dict
    procedure: dict
    allow_synapt: bool
    synapt_mode: str
    synapt_tried: bool
    force_local: bool
    synapt_history: dict


def _jira() -> JiraPlugin:
    return registry.get("jira")  # type: ignore[return-value]


def _query_context(state: InvestigationState) -> dict:
    text = state["issue"]["query_text"]
    return {"order_type": field(text, "Order Type", "OrderType", "Order Type Failed"),
            "order_reason": field(text, "Order Reason", "OrderReason", "Reason"),
            "release": field(text, "Release", "Release Version", "Software Release"),
            "account_type": field(text, "Account type", "Customer Segment"),
            "billing_type": field(text, "Type of Payment", "Billing Type"),
            "target_system": field(text, "Target System")}


def _ticket_context(state: InvestigationState) -> dict:
    result = dict(state["issue"].get("ticket_context") or {})
    if "related_tickets" in state:
        result["related_open_tickets"] = state["related_tickets"]
    return result


def _route(state: InvestigationState) -> dict:
    if "jira" not in {item["name"] for item in registry.catalog()}:
        raise RuntimeError("Jira plugin is not registered")
    systems = ["jira"]
    systems.extend(item["name"] for item in specialist_registry.catalog()
                   if item["name"] != "jira" and item["configured"])
    return {"selected_systems": systems, "routing_applied": True,
            "deadline": state.get("deadline", monotonic() + state["settings"]["investigation_timeout_seconds"]),
            "retrieval_route": [], "review_required": False,
            "allow_rovo": not state.get("local_only", False) and config_value("JIRA_HISTORY_BACKEND") == "rovo",
            **_synapt_route(state)}


def _synapt_route(state: InvestigationState) -> dict:
    """Effective Synapt mode for this run. A local-only preview or missing
    credentials turn Synapt off, whatever the setting says."""
    mode = state["settings"].get("synapt_mode", "fallback")
    if mode not in SYNAPT_MODES or state.get("local_only", False) or not _synapt_configured():
        mode = "off"
    return {"synapt_mode": mode, "allow_synapt": mode != "off", "synapt_tried": False}


# off: never; fallback (default): only when the other evidence is insufficient;
# always: alongside Rovo MCP on every run; only: Synapt alone, with local search
# as the safety net when Synapt is unavailable or finds nothing.
SYNAPT_MODES = ("off", "fallback", "always", "only")


def _synapt_configured() -> bool:
    from . import synapt
    return synapt.configured()


def _load(state: InvestigationState) -> dict:
    started = monotonic()
    try:
        _, issue = routing.stage(state, 10, _jira().issue, state["issue_key"], reserve=2)
        status, reason = "success", "Current Jira ticket loaded"
    except Exception as exc:
        status, reason = routing.failure_status(exc), "Current Jira ticket could not be loaded; review required"
        issue = {"key": state["issue_key"], "updated": "", "query_text": "", "summary": ""}
    return {"issue": issue, "issue_key": issue["key"], "issue_load_status": status,
            "retrieval_route": routing.event(state, "ticket", status, reason, started)}


def _related_tickets(state: InvestigationState) -> dict:
    from .related_tickets import lookup
    started = monotonic()
    if state.get("issue_load_status") != "success" or not state["settings"].get("related_ticket_lookup_enabled", True):
        result = {"status": "skipped", "tickets": [], "reason": "Live related-ticket lookup is disabled or the ticket could not be loaded."}
    else:
        try:
            settings = state["settings"]
            bounded = partial(lookup, projects=settings.get("related_ticket_projects", "SAC"),
                              history_days=settings.get("related_history_days", 90),
                              comment_limit=settings.get("related_comment_limit", 3),
                              identity_max_age_days=settings.get("related_identity_max_age_days", 365))
            result = routing.stage(state, settings["related_ticket_timeout_seconds"], bounded,
                _jira(), state["issue"], settings["related_ticket_limit"], reserve=2)
        except Exception as exc:
            result = {"status": routing.failure_status(exc), "tickets": [],
                      "reason": "Open-ticket lookup could not complete; check related work in Jira before acting."}
    result["elapsed_ms"] = round((monotonic() - started) * 1000)
    return {"related_tickets": result}


def _run_specialist(state: InvestigationState, name: str) -> dict:
    specialist = specialist_registry.get(name)
    if name not in state.get("selected_systems", []):
        result = {"specialist": name, "status": "skipped", "findings": [],
                  "summary": "Not selected by the router."}
    else:
        try:
            result = routing.stage(state, 45 if name == "salesforce" else 10, specialist.invoke, {"query_text": state["issue"]["query_text"],
                                        "issue": state["issue"],
                                        "temperature": state["settings"]["temperature"],
                                        "langfuse_enabled": state["settings"]["langfuse_enabled"]}, reserve=2)
        except Exception as exc:
            result = {"specialist": name, "status": "unavailable", "findings": [],
                      "summary": f"Specialist unavailable ({type(exc).__name__})."}
            storage.audit("system", "specialist_failed", state["issue_key"],
                          {"investigation_id": state["id"], "specialist": name,
                           "error_type": type(exc).__name__})
    return {"specialist_findings": {name: result}}


def _candidate_update(candidates: list[dict]) -> dict:
    candidates = deepcopy(candidates)
    source_tiers = {}
    for candidate in candidates:
        key = candidate.get("key") or candidate.get("filename") or ""
        tier, _ = source_quality(candidate.get("type", "ticket"), candidate,
                                 candidate.get("comment", ""))
        source_tiers[key] = tier
        candidate["source_tier"] = tier
    return {"candidates": candidates, "pool_candidates": candidates,
            "source_tiers": source_tiers, "rerank": []}


def _local_retrieve(state: InvestigationState) -> dict:
    started = monotonic()
    issue, settings = state["issue"], state["settings"]
    synapt_only = state.get("synapt_mode") == "only" and not state.get("force_local")
    step, error = parse_failure(issue["query_text"])
    history = {"candidates": [], "query_step": step, "query_error": error, "backend": "local"}
    excluded = {issue["key"], *storage.rejected_candidates(issue["key"])}
    rule = None
    status = "unavailable"
    fallback_status = None
    if state["issue_load_status"] == "success":
        rule = _jira().approved_rule(issue["query_text"])
        if rule and f"RULE:{rule['id']}" in excluded:
            rule = None
        if synapt_only:
            status = "skipped"
        else:
            try:
                # A fixed local search limit applies when set (0 = the remaining budget), reserving time to assess
                # evidence and return a result after local retrieval completes.
                history = routing.stage(state, settings["local_search_timeout_seconds"]
                                        or settings["investigation_timeout_seconds"],
                                        _jira().search_local_history, issue["query_text"],
                                        settings["retrieval_top_k"], settings["min_match_score"],
                                        excluded, reserve=20)
                status = "success"
            except Exception as exc:
                status = routing.failure_status(exc)
                try:
                    history = routing.stage(state, 3, _jira().search_local_keyword_history,
                                            issue["query_text"], settings["retrieval_top_k"],
                                            settings["min_match_score"], excluded, reserve=2)
                    fallback_status = "success"
                except Exception as fallback_exc:
                    fallback_status = routing.failure_status(fallback_exc)
    history.update(local_available=status == "success" or fallback_status == "success", rovo_available=False)
    # Matching SOPs always join the past tickets, so the reranker and the drafting
    # model see both; with ~20,000 tickets an SOP rarely wins a shared top-k slot.
    sops, sop_status, sop_started = [], "skipped", monotonic()
    if state["issue_load_status"] == "success":
        try:
            sops = routing.stage(state, 5, sop_candidates, issue["query_text"],
                                 excluded | {item["key"] for item in history["candidates"]}, reserve=20)
            sop_status = "success"
        except Exception as exc:
            sop_status = routing.failure_status(exc)
    pool = history["candidates"][:max(0, settings["rerank_pool_k"] - len(sops))]
    candidates = [*pool, *sops]
    route = routing.event(state, "local_search", status,
                "Synapt-only mode: local search is kept as the safety net" if status == "skipped" else
                ("Synapt found nothing usable; local search ran as the safety net. " if state.get("force_local") else "")
                + ("Local semantic and lexical search completed" if status == "success" else
                   "Local retrieval had a technical failure"), started,
                candidate_count=len(history["candidates"]) if status == "success" else 0,
                requested_top_k=settings["retrieval_top_k"])
    route = routing.event({**state, "retrieval_route": route}, "sop_search", sop_status,
                          f"{len(sops)} matching SOP passage(s) added to the evidence" if sop_status == "success"
                          else "SOP search did not complete", sop_started, candidate_count=len(sops))
    if history.get("retrieval_timings"):
        route[-1]["timings"] = history["retrieval_timings"]
    if fallback_status is not None:
        route.append({"stage": "local_keyword_fallback", "status": fallback_status,
                      "reason": "Keyword search completed after local retrieval failure" if fallback_status == "success"
                                else "Keyword fallback did not complete",
                      "candidate_count": len(history["candidates"]) if fallback_status == "success" else 0})
    return {**_candidate_update(candidates), "history": history, "rule": rule,
            "excluded_sources": sorted(excluded), "retrieval_phase": "local",
            "search_status": {"local": status},
            "retrieval_route": route}


def _routing_policy(state: InvestigationState) -> dict | None:
    return {"min_relevance": state["settings"]["routing_min_llm_relevance"]} if state.get("routing_applied") else None


def _after_local_search(state: InvestigationState) -> str:
    # Default: retrieve top K from both sources, then pay for one combined
    # relevance assessment. Local-first remains an explicit configurable mode.
    loaded = state["issue_load_status"] == "success" and not state.get("rule")
    if state.get("synapt_mode") == "only" and loaded and not state.get("force_local"):
        return "synapt"
    if (_external_search(state) and loaded
            and state["settings"].get("rovo_mcp_always_search", True)):
        return "mcp"
    return "rerank"


def _external_search(state: InvestigationState) -> bool:
    """The first external pass: Rovo MCP, plus Synapt only in 'always' mode."""
    return bool(state["allow_rovo"] or state.get("synapt_mode") == "always")


def _synapt_fallback_available(state: InvestigationState) -> bool:
    return (state.get("synapt_mode") == "fallback" and not state.get("synapt_tried")
            and state["issue_load_status"] == "success")


def _assess(state: InvestigationState) -> dict:
    started = monotonic()
    result = assess_routing_evidence(state.get("pool_candidates", state.get("candidates", [])),
        state["history"].get("query_step", ""), state["history"].get("query_error", ""),
        _query_context(state), state["settings"])
    if state.get("rule"):
        result.update(sufficient=True, status="sufficient", conflicting=False,
                      reason="An approved matching rule supplies the procedure")
    phase = state["retrieval_phase"]
    # A local-only pass may still escalate to Rovo; a later pass is final.
    review = not result["sufficient"] and (phase != "local" or not state["allow_rovo"]
                                           or state["issue_load_status"] != "success")
    return {"routing_assessment": result, "review_required": review,
            "retrieval_route": routing.event(state, phase + "_evidence", result["status"],
                                              result["reason"], started)}


def _after_local(state: InvestigationState) -> str:
    if (state["routing_assessment"]["sufficient"] or state["issue_load_status"] != "success"
            or state.get("synapt_mode") == "only"):      # 'only' reaches here via the safety net
        return "ready"
    if _external_search(state):
        return "mcp"
    return "synapt" if _synapt_fallback_available(state) else "ready"


def _after_combined(state: InvestigationState) -> str:
    if not state["routing_assessment"]["sufficient"] and _synapt_fallback_available(state):
        return "synapt"
    return "ready"


def _synapt_fallback(state: InvestigationState) -> dict:
    """Synapt as its own pass: fallback mode after insufficient evidence, or 'only' mode."""
    return {**_run_synapt(state), "synapt_tried": True}


def _synapt_merge(state: InvestigationState) -> dict:
    found = state.get("synapt_history") or {"candidates": []}
    candidates = routing.merge(state.get("pool_candidates", []), {"candidates": found.get("candidates") or []},
                               state["settings"]["rerank_pool_k"])
    history = {**state["history"], "synapt_available": found.get("status") == "success"}
    return {**_candidate_update(candidates), "history": history, "retrieval_phase": "synapt"}


def _after_synapt(state: InvestigationState) -> str:
    found = state.get("synapt_history") or {}
    if (state.get("synapt_mode") == "only" and not state.get("rule")
            and (found.get("status") != "success" or not found.get("candidates"))):
        # No past ticket from Synapt. An SOP may already be in the pool, but that is no
        # reason to leave the past tickets unsearched.
        return "local"
    return "ready"


def _local_safety_net(state: InvestigationState) -> dict:
    update = _local_retrieve({**state, "force_local": True})
    update["search_status"] = {**state.get("search_status", {}), **update["search_status"]}
    return {**update, "force_local": True}


def _mcp_retrieve(state: InvestigationState) -> dict:
    started = monotonic()
    if not state["allow_rovo"]:      # reached only because Synapt opened the external path
        return {"remote_history": {"candidates": [], "status": "skipped"},
                "search_status": {**state["search_status"], "mcp": "skipped"}}
    try:
        remote = routing.stage(state, state["settings"]["rovo_retrieval_budget_seconds"],
            _jira().search_rovo_candidates, state["issue"]["query_text"],
            state["settings"]["retrieval_top_k"], set(state["excluded_sources"]), reserve=2)
    except Exception as exc:
        remote = {"candidates": [], "status": routing.failure_status(exc)}
    return {"remote_history": remote,
            "search_status": {**state["search_status"], "mcp": remote["status"]},
            "retrieval_route": routing.event(state, "rovo_mcp", remote["status"],
                "MCP search and evidence fetch completed" if remote["status"] == "success" else
                "MCP retrieval was incomplete; useful local evidence retained", started,
                candidate_count=len(remote.get("candidates", [])), requested_top_k=state["settings"]["retrieval_top_k"])}


# Synapt is a finder, never a source of truth: it proposes ticket keys that already
# passed quality.same_failure against their exported failure signature, and each key
# is then re-read from live Jira through the same fetch_resolution_candidate the Rovo
# path uses. The resolution text, source tier, feedback and workaround version all come
# from Jira; the combined reranker and evidence gate then treat it like any candidate.
SYNAPT_MAX_KEYS = 5


def _synapt_candidates(state: InvestigationState) -> dict:
    from . import synapt
    found = synapt.verified_workarounds(state["issue"]["query_text"],
                                        top_k=state["settings"]["retrieval_top_k"],
                                        context=_query_context(state))
    excluded = set(state.get("excluded_sources", []))
    keys = list(dict.fromkeys(m["key"] for m in found["matches"]
                              if m.get("key") and m["key"] not in excluded))[:SYNAPT_MAX_KEYS]
    candidates = []
    for rank, key in enumerate(keys, 1):
        candidate = _jira().fetch_resolution_candidate(key)
        if candidate:
            candidate["retrieval_origins"] = ["synapt"]
            candidate["synapt_rank"] = rank
            candidates.append(candidate)
    status = "no_signature" if found["status"] == "unstructured_query" else "success"
    return {"candidates": candidates, "status": status, "verified_keys": keys,
            "rejected": len(found["rejected"])}


def _synapt_retrieve(state: InvestigationState) -> dict:
    """Synapt inside the first external pass, which only 'always' mode uses."""
    if state.get("synapt_mode") != "always":
        return {"synapt_history": {"candidates": [], "status": "skipped"}}
    return {**_run_synapt(state), "synapt_tried": True}


def _run_synapt(state: InvestigationState) -> dict:
    started = monotonic()
    try:
        found = routing.stage(state, state["settings"]["synapt_retrieval_budget_seconds"],
                              _synapt_candidates, state, reserve=2)
    except Exception as exc:
        found = {"candidates": [], "status": routing.failure_status(exc)}
    reason = {"success": f"Synapt search completed; {len(found['candidates'])} same-failure "
                         f"ticket(s) confirmed from Jira, {found.get('rejected', 0)} rejected",
              "no_signature": "Ticket has no failed step and error to verify Synapt results against",
              }.get(found["status"], "Synapt search was unavailable; other evidence retained")
    return {"synapt_history": found,
            "search_status": {**state["search_status"], "synapt": found["status"]},
            "retrieval_route": routing.event(state, "synapt", found["status"], reason, started,
                candidate_count=len(found["candidates"]),
                requested_top_k=state["settings"]["retrieval_top_k"])}


def _external_history(state: InvestigationState) -> dict:
    """Rovo's result with Synapt's confirmed tickets appended (deduplicated by key).
    Rovo's rejected keys still apply; Synapt rejections are not Jira rejections."""
    rovo = state.get("remote_history") or {"candidates": [], "status": "skipped"}
    synapt = state.get("synapt_history") or {"candidates": []}
    by_key = {c["key"]: deepcopy(c) for c in rovo.get("candidates") or []}
    combined = [*by_key.values()]
    for candidate in synapt.get("candidates") or []:
        existing = by_key.get(candidate["key"])
        if existing:
            existing["retrieval_origins"] = list(dict.fromkeys(
                [*(existing.get("retrieval_origins") or ["rovo"]), "synapt"]))
        else:
            combined.append(candidate)
    return {**rovo, "candidates": combined}


def _merge_history(state: InvestigationState) -> dict:
    external = _external_history(state)
    candidates = routing.merge(state.get("pool_candidates", []), external,
                                state["settings"]["rerank_pool_k"])
    synapt_status = (state.get("synapt_history") or {}).get("status", "skipped")
    history = {**state["history"], "backend": "local_then_rovo",
               "rovo_available": state["remote_history"]["status"] in {"success", "partial"},
               "synapt_available": synapt_status == "success"}
    return {**_candidate_update(candidates), "history": history, "retrieval_phase": "combined"}


def _draft_citations(draft: dict) -> set[str]:
    return {citation["source_key"] for step in draft.get("steps", [])
            for citation in [step, *step.get("supporting_sources", [])]}










def _score_relevance(state: InvestigationState) -> tuple[dict[str, dict], str | None, dict]:
    """The model relevance call alone; it runs in a bounded stage."""
    cache_info: dict = {"status": "miss"}
    scores, trace_id = rerank_candidates(
        state["issue"]["query_text"], deepcopy(state.get("candidates") or []),
        state["settings"]["rerank_temperature"],
        state["settings"]["langfuse_enabled"], state["settings"], cache_info)
    return scores, trace_id, cache_info


def _rerank(state: InvestigationState) -> dict:
    """Model relevance plus deterministic ranking, in one call (used directly by tests)."""
    if state.get("rule") or not state.get("candidates"):
        return _rank(state, {}, None, {"status": "disabled"}, "not_needed")
    if not state["settings"]["llm_rerank_enabled"]:
        return _rank(state, {}, None, {"status": "disabled"}, "disabled")
    try:
        scores, trace_id, cache_info = _score_relevance(state)
        status = "partial" if cache_info.get("partial_scores") else "success"
    except Exception as exc:
        scores, trace_id, cache_info, status = {}, None, {"status": "scoring_failed"}, routing.failure_status(exc)
        storage.audit("system", "llm_rerank_failed", state["issue_key"],
                      {"investigation_id": state["id"], "error_type": type(exc).__name__})
    return _rank(state, scores, trace_id, cache_info, status)


def _rank(state: InvestigationState, llm_scores: dict[str, dict], trace_id: str | None,
          cache_info: dict, rerank_status: str) -> dict:
    """Deterministic ranking and eligibility. It always runs, so a model timeout keeps
    the retrieved, ordered evidence; unscored candidates stay unverified."""
    raw_candidates = deepcopy(state.get("candidates") or [])
    if state.get("rule") or not raw_candidates:
        return {"candidates": [], "pool_candidates": [], "rerank": [],
                "rerank_trace_id": None, "rerank_status": "not_needed"}
    if rerank_status in {"success", "partial"}:
        storage.audit("system", "rerank_cache_lookup", state["issue_key"],
                      {"investigation_id": state["id"], **cache_info})
    query_step = state["history"].get("query_step", "")
    query_error = state["history"].get("query_error", "")
    candidates = []
    query_context = _query_context(state)
    for candidate in raw_candidates:
        key = candidate.get("key") or candidate.get("filename") or ""
        version = candidate.get("workaround_version") or {}
        votes = storage.feedback_stats(key, query_step, query_error, version.get("id", ""))
        total = votes["up"] + votes["down"]
        # Beta(2,2) prior shrinks sparse feedback toward a neutral 0.5.
        human_score = (votes["up"] + 2.0) / (total + 4.0)
        automated = storage.workaround_outcome_stats(version.get("id", "")) if version else {
            "succeeded": 0, "failed": 0}
        automated_total = automated["succeeded"] + automated["failed"]
        automated_score = ((automated["succeeded"] + 2.0) / (automated_total + 4.0)
                           if automated_total else 0.5)
        evidence_total = total + automated_total
        outcome_evidence_score = (
            (human_score * total + automated_score * automated_total) / evidence_total
            if evidence_total else 0.5)
        candidate.update({
            "llm_score": llm_scores.get(key, {}).get("llm_score", 0.5),
            "relevance_verified": key in llm_scores,
            "llm_reason": llm_scores.get(key, {}).get("llm_reason", "LLM score unavailable"),
            "human_score": human_score,
            "human_up": votes["up"], "human_down": votes["down"],
            "feedback_net": votes["up"] - votes["down"],
            "automated_successes": automated["succeeded"],
            "automated_failures": automated["failed"],
            "outcome_evidence_score": outcome_evidence_score,
        })
        ranked = rank_candidate(candidate, query_step, query_error, query_context,
                                state["settings"], candidate.get("keyword_rank"))
        if ranked is None:
            # A conflicting explicit error code is a different failure, even if
            # Rovo or the vector retriever returned it in the candidate set.
            continue
        candidate.update(ranked)
        # 8010 ranks by the deterministic failure score plus bounded boosts.
        # The displayed match remains the unboosted failure score.
        candidate["composite_score"] = candidate["score"]
        candidates.append(candidate)
    candidates.sort(key=candidate_order, reverse=True)
    candidates = prioritize_candidates(
        candidates, state["settings"]["min_match_score"], state.get("source_tiers") or {},
        query_step, query_error, _query_context(state), _routing_policy(state))
    ranked = [{"key": item.get("key") or item.get("filename") or "",
               "workaround_version_id": (item.get("workaround_version") or {}).get("id", ""),
               "retrieval_score": round(item["retrieval_score"], 4),
               "semantic_score": round(item.get("semantic_score", item.get("score", 0.0)), 4),
               "step_lex": item.get("step_lex"), "error_lex": item.get("error_lex"),
               "hybrid_adj": item.get("hybrid_adj", 0.0),
               "feedback_adj": item.get("feedback_adj", 0.0),
               "order_adj": item.get("order_adj", 0.0),
               "resolution_quality": item.get("resolution_quality", 0.0),
               "updated_at": item.get("updated_at", ""),
               "local_rank": item.get("local_rank"),
               "rovo_rank": item.get("rovo_rank"),
               "llm_score": round(item["llm_score"], 4),
               "human_score": round(item["human_score"], 4),
               "human_up": item["human_up"], "human_down": item["human_down"],
               "automated_successes": item["automated_successes"],
               "automated_failures": item["automated_failures"],
               "outcome_evidence_score": round(item["outcome_evidence_score"], 4),
               "composite_score": round(item["composite_score"], 4),
               "rank_score": round(item["rank_score"], 4),
               "ranking_policy": PIPELINE_VERSION,
               "eligibility_tier": item["eligibility_tier"],
               "eligibility_reasons": item["eligibility_reasons"],
               "llm_reason": item["llm_reason"], "llm_cache": cache_info}
              for item in candidates]
    # Matched SOPs travel with the top past tickets instead of competing for their slots.
    # The reranker grades SOPs like tickets (no resolution date, longer text), so an SOP
    # whose declared failure matched strongly needs only a moderate relevance score.
    is_sop = lambda item: "sop" in (item.get("retrieval_origins") or [])
    tickets = distinct_procedures([item for item in candidates if not is_sop(item)],
                                  state["settings"]["jira_review_top_k"])
    sops = [item for item in candidates if is_sop(item) and item.get("relevance_verified")
            and item.get("sop_match", 0) >= SOP_REVIEW_MATCH
            and item.get("llm_score", 0) >= SOP_MIN_RELEVANCE][:SOP_DRAFT_LIMIT]
    selected = [item for item in candidates if any(item is chosen for chosen in (*tickets, *sops))]
    return {"candidates": selected,
            "pool_candidates": candidates, "rerank_status": rerank_status,
            "rerank": ranked, "rerank_trace_id": trace_id}


RERANK_REASONS = {
    "success": "Real relevance assessment completed",
    "partial": "Relevance was assessed for some candidates; the rest remain unverified",
    "not_needed": "No candidates needed a relevance assessment",
    "disabled": "AI relevance assessment is disabled; results require review",
    "timeout": "AI validation incomplete: the relevance assessment timed out; matching history is kept for review",
    "unavailable": "AI validation incomplete: the relevance model was unavailable; matching history is kept for review",
    "error": "AI validation incomplete: the relevance assessment failed; matching history is kept for review",
}


def _bounded_rerank(state: InvestigationState) -> dict:
    """Only the model call is bounded. Ranking runs on the graph thread afterwards, so a
    timeout or error keeps the retrieved candidates in deterministic order."""
    started = monotonic()
    scores, trace_id, cache_info = {}, None, {"status": "disabled"}
    if state.get("rule") or not state.get("candidates"):
        status = "not_needed"
    elif not state["settings"]["llm_rerank_enabled"]:
        status = "disabled"
    else:
        try:
            # The model scores a bounded shortlist; the rest of the pool keeps its
            # deterministic order and stays unverified.
            shortlist = {**deepcopy(state), "candidates": deepcopy(
                (state.get("candidates") or [])[:state["settings"]["rerank_shortlist_k"]])}
            scores, trace_id, cache_info = routing.stage(
                state, state["settings"]["routing_rerank_timeout_seconds"], _score_relevance,
                shortlist, reserve=2)
            status = "partial" if cache_info.get("partial_scores") else "success"
        except Exception as exc:
            status, cache_info = routing.failure_status(exc), {"status": "scoring_failed"}
            storage.audit("system", "llm_rerank_failed", state["issue_key"],
                          {"investigation_id": state["id"], "error_type": type(exc).__name__,
                           "failure_status": status})
    result = _rank(state, scores, trace_id, cache_info, status)
    result["retrieval_route"] = routing.event(state, state["retrieval_phase"] + "_reranker",
        result["rerank_status"], RERANK_REASONS.get(result["rerank_status"], RERANK_REASONS["error"]), started,
        candidate_count=len(state.get("candidates") or []))
    return result


def _package(state: InvestigationState, candidates: list[dict] | None = None) -> dict:
    """The one attributed evidence package for synthesis, validation and rendering."""
    history = state.get("history") or {}
    return procedure.build_package(
        state["issue"], state.get("candidates") or [] if candidates is None else candidates,
        state.get("related_tickets"), history.get("query_step", ""), history.get("query_error", ""),
        _query_context(state))


def _draft_impl(state: InvestigationState) -> dict:
    # A review lead may only cite sources that already passed the review checks.
    reviewing = bool(state.get("review_required"))
    candidates = (_review_candidates(state) or _related_candidates(state)) if reviewing else (state.get("candidates") or [])
    specialist = specialist_registry.get("jira")
    if state.get("rule"):
        result = specialist.invoke({"rule": state["rule"]})
        return {"draft": result["draft"], "trace_id": None, "branch_drafts": {}, "branch_agreement": "approved_rule"}
    try:
        result = specialist.invoke({
            "package": _package(state, candidates), "rule": None,
            "temperature": state["settings"]["temperature"],
            "timeout": max(1.0, remaining(DRAFT_STAGE_SECONDS) - 2),
            "use_cache": state["settings"].get("semantic_cache_enabled", True)})
    except Exception as exc:
        # A failed model call cannot authorize a procedure; keep the evidence, labelled.
        storage.audit("system", "jira_draft_failed", state["issue_key"],
                      {"reason": type(exc).__name__, "investigation_id": state["id"]})
        return _review_draft(state, routing.failure_status(exc))
    found = result.get("procedure") or procedure.evidence_only(_package(state, candidates), "no_sources")
    return {"draft": result["draft"], "procedure": found, "trace_id": result.get("trace_id"),
            "branch_drafts": {}, "branch_agreement": result.get("branch_agreement", "none"),
            "review_required": bool(state.get("review_required") or found.get("review_required"))}


DRAFT_STAGE_SECONDS = 30


def _draft(state: InvestigationState) -> dict:
    try:
        return routing.stage(state, DRAFT_STAGE_SECONDS, _draft_impl, deepcopy(state), reserve=2)
    except Exception as exc:
        return _review_draft(state, routing.failure_status(exc))


SOP_REVIEW_MATCH = 0.8
SOP_DRAFT_LIMIT = 2
SOP_MIN_RELEVANCE = 0.5


def _review_candidates(state: InvestigationState) -> list[dict]:
    """Keep applicable, really reranked evidence separate from fallback health."""
    if state.get("issue_load_status") != "success":
        return []
    step, error = state["history"].get("query_step", ""), state["history"].get("query_error", "")
    context = _query_context(state)
    # A curated SOP that the SOP search matched strongly is a review source even when its
    # declared step or order reason differs slightly from this ticket's.
    sop_fit = lambda source: "sop" in (source.get("retrieval_origins") or []) and source.get("sop_match", 0) >= SOP_REVIEW_MATCH
    return [source for source in state.get("candidates", [])
            if (same_failure(step, error, source, context) or sop_fit(source))
            and source_quality(source.get("type", "ticket"), source, source.get("comment", ""))[0] != "low"
            and routing_source_quality(source, step, error, context,
                state["settings"]["routing_min_llm_relevance"])[0] in {"high", "medium"}]




def _related_candidates(state: InvestigationState) -> list[dict]:
    """Eligible sources from a related failure or context (e.g. another order reason or
    customer segment). With no same-failure source they can still give a conditional
    lead for review, never an unconditional fix."""
    if state.get("issue_load_status") != "success":
        return []
    step, error = state["history"].get("query_step", ""), state["history"].get("query_error", "")
    context = _query_context(state)
    return [source for source in state.get("candidates") or []
            if failure_relation(step, error, source, context) == "related"
            and source_quality(source.get("type", "ticket"), source, source.get("comment", ""))[0] != "low"][:4]


def _review_draft(state: InvestigationState, failure: str = "review_path") -> dict:
    """No model call: keep the matching evidence as labelled history, never as fix steps.

    Raw historical notes are past observations. Without a synthesized and validated
    procedure they are shown under "Historical evidence — procedure not validated".
    """
    step, error = state["history"].get("query_step", ""), state["history"].get("query_error", "")
    context = _query_context(state)
    matching = _review_candidates(state) or [
        candidate for candidate in state.get("candidates") or []
        if failure_relation(step, error, candidate, context) in {"same", "related"}]
    return {"review_required": True,
            "procedure": procedure.evidence_only(_package(state, matching), failure),
            "draft": {"decline": True, "steps": [],
                      "reason": "Evidence or investigation time is insufficient; manual review required"}}


REVIEW_DRAFT_MIN_SECONDS = 30


def _writer_route(state: InvestigationState) -> str:
    if monotonic() >= state["deadline"] - 2:
        return "review"
    if state.get("review_required"):
        # Thin or conflicting evidence, local or combined with Rovo, still gets a synthesized,
        # validated procedure when time allows; differing procedures become separate options.
        # The gate keeps it under review; without time or reviewable sources the no-model
        # evidence path is used.
        if state["deadline"] - monotonic() >= REVIEW_DRAFT_MIN_SECONDS and (
                _review_candidates(state) or _related_candidates(state)):
            return "jira"
        return "review"
    return "jira"




def _gate(state: InvestigationState) -> dict:
    tier, reasons = proposal_quality(
        state.get("rule"), state.get("candidates") or [], state.get("draft"),
        state["settings"]["min_match_score"], state.get("source_tiers") or {},
        state["history"].get("query_step", ""),
        state["history"].get("query_error", ""), _query_context(state), _routing_policy(state))
    if (not state["history"].get("local_available", True)
        and state.get("candidates")
        and "Best raw historical match is below the posting threshold" in reasons):
        tier = "medium"
        reasons = ["Local similarity search was unavailable; Rovo lead requires manual review",
                   *reasons]
    if (state.get("candidates")
        and "rovo" in (state["candidates"][0].get("retrieval_origins") or [])
        and "local" not in (state["candidates"][0].get("retrieval_origins") or [])
        and "Best raw historical match is below the posting threshold" in reasons):
        tier = "medium"
        reasons = ["Rovo supplied the historical lead; manual verification is required",
                   *reasons]
    draft = state.get("draft") or {}
    review_sources = _review_candidates(state) if state.get("routing_applied") else []
    support_errors = draft_support_reasons(state.get("candidates", []), draft) if (
        draft.get("steps") and not state.get("rule")) else []
    if (draft.get("decline") or not draft.get("steps") or len(draft.get("steps") or []) > 5):
        # A missing draft or exhausted fallback budget does not erase Medium
        # source evidence. It still cannot authorize an actionable comment.
        tier = "medium" if tier == "medium" and review_sources else "low"
        reasons = ["No concise, actionable draft is available for posting; manual review required",
                   *reasons]
    if support_errors:
        tier = "low"
        reasons = [*support_errors, *reasons]
    if state.get("branch_agreement") == "different_procedures":
        tier = "low"
        reasons = ["Local and Rovo proposed different procedures; manual comparison is required",
                   *reasons]
    review_required = state.get("review_required", False)
    if state.get("routing_assessment", {}).get("status") == "ambiguous":
        review_required = True
        tier = "medium" if tier == "high" else tier
        reasons = ["Historical procedures need prerequisite comparison before execution", *reasons]
    extracted = state["issue"].get("ticket_context") or {}
    missing_context = [name for name in ("account_type", "billing_type", "step", "error")
                       if extracted and not extracted.get("values", {}).get(name)]
    if missing_context or extracted.get("conflicts"):
        review_required = True
        reasons = ["Ticket context needs review: " + ", ".join(missing_context or ["conflicting source values"]), *reasons]
        tier = "medium" if tier == "high" else tier
    if (extracted.get("identifiers") or {}).get("conflicts"):
        review_required = True
        reasons = ["Ticket identifiers conflict between structured fields and description; verify the current order and customer", *reasons]
        tier = "medium" if tier == "high" else tier
    found = state.get("procedure") or {}
    validated = draft.get("validated_by") == PROCEDURE_VALIDATOR and bool(draft.get("steps"))
    unconfirmed = [row["source_id"] for row in found.get("relevant_history") or []
                   if row.get("cited") and not row.get("confirmed", True)]
    if validated and unconfirmed:
        # A cancelled ticket's diagnosis is a lead, never verified repair evidence.
        review_required = True
        tier = "medium" if tier == "high" else tier
        reasons = ["A cited source was cancelled after its diagnosis; the action was never confirmed", *reasons]
    if validated and (len(found.get("procedure_options") or []) > 1
                      or state.get("routing_assessment", {}).get("conflicting")):
        # Differing procedures are shown as labelled alternatives, never as one confident answer.
        review_required = True
        tier = "medium" if tier == "high" else tier
        reasons = ["Historical procedures differ; compare the options' conditions before choosing one", *reasons]
    cited_rows = [row for row in found.get("relevant_history") or [] if row.get("cited")]
    related_only = validated and cited_rows and all(row.get("failure_relation") == "related" for row in cited_rows)
    if related_only:
        # Every cited source failed in a related context: a conditional lead for review,
        # never an unconditional fix and never "no workaround".
        review_required = True
        tier = "medium"
        reasons = ["Historical evidence comes from a related failure or context; confirm it applies before acting",
                   *reasons]
    if state.get("routing_applied"):
        review_keys = {source["key"] for source in review_sources}
        if related_only:
            review_keys |= {row["source_id"] for row in cited_rows}
        if ((state.get("routing_assessment", {}).get("conflicting") and not validated)
                or (tier == "medium" and not draft.get("decline")
                    and not _draft_citations(draft).issubset(review_keys))):
            tier = "low"
        if tier != "high" or review_required:
            review_required = True
            reasons = ["Source validation or safety checks require manual review", *reasons]
        if tier == "low":
            draft = {"decline": True, "reason": "Evidence or safety validation requires manual review", "steps": []}
    candidates = prioritize_candidates(
        state.get("candidates") or [], state["settings"]["min_match_score"],
        state.get("source_tiers") or {}, state["history"].get("query_step", ""),
        state["history"].get("query_error", ""), _query_context(state), _routing_policy(state))
    if tier in {"high", "medium"} and not state.get("rule") and draft.get("steps"):
        # Comment attribution, version and feedback must identify the actual action source.
        primary = state["draft"]["steps"][0]["source_key"]
        candidates.sort(key=lambda candidate: (candidate.get("key") or candidate.get("filename")) != primary)
    cited = [candidate for candidate in candidates
             if (candidate.get("key") or candidate.get("filename")) in _draft_citations(draft)]
    if (any(candidate.get("evidence_conditions") for candidate in cited)
            or (found.get("risks") if found else any(candidate.get("destructive_action") for candidate in cited))
            or (found and draft.get("steps") and found.get("review_required"))):
        # A destructive, step-bypassing or diagnosis-conditional action, or missing context,
        # always needs a person's decision.
        review_required = True
    decision = state.get("supervisor_result") or {}
    decision.update({"draft": draft, "confidence": tier,
                     "confidence_reasons": reasons})
    assessment = _result_assessment(state, tier, reasons, draft, candidates, cited, review_required)
    return {"tier": tier, "reasons": reasons, "supervisor_result": decision, "assessment": assessment,
            "candidates": candidates, "review_required": review_required, "draft": draft}


VALIDATION_INCOMPLETE = {"timeout", "unavailable", "error"}


def _result_assessment(state: InvestigationState, tier: str, reasons: list[str], draft: dict,
                       candidates: list[dict], cited: list[dict], review_required: bool) -> dict:
    """Separate what was found from how strong, applicable and validated it is.

    outcome is one of: supported_suggestion, conditional_suggestion, no_matches,
    weak_or_incompatible_evidence, validation_incomplete, dependency_unavailable,
    drafting_failed. Similarity is never a probability of success.
    """
    search = state.get("search_status") or {}
    rerank_status = state.get("rerank_status", "")
    has_steps = bool(draft.get("steps")) and not draft.get("decline")
    found = state.get("procedure") or {}
    conditions = list(dict.fromkeys(condition for candidate in cited
                                    for condition in candidate.get("evidence_conditions") or []))
    risks = found.get("risks") if found else [
        {"kind": "destructive", "operation": "destructive"} for c in cited if c.get("destructive_action")]
    cited_rows = [row for row in found.get("relevant_history") or [] if row.get("cited")]
    if cited_rows and all(row.get("failure_relation") == "related" for row in cited_rows):
        risks = [{"kind": "related_context", "text": "Every cited source failed in a related context."}, *(risks or [])]
    if state.get("issue_load_status") not in (None, "success") or (
            search.get("local") not in (None, "success", "skipped") and not candidates):
        outcome = "dependency_unavailable"
    elif not candidates:
        outcome = "no_matches"
    elif has_steps and tier in {"high", "medium"}:
        outcome = "conditional_suggestion" if conditions or risks else "supported_suggestion"
    elif rerank_status in VALIDATION_INCOMPLETE or found.get("failure") in VALIDATION_INCOMPLETE:
        outcome = "validation_incomplete"
    elif found.get("validation_status") == "validation_failed":
        outcome = "drafting_failed"
    elif any("draft" in reason.casefold() and "no concise" not in reason.casefold() for reason in reasons) \
            or (state.get("draft_status") in VALIDATION_INCOMPLETE):
        outcome = "drafting_failed"
    else:
        outcome = "weak_or_incompatible_evidence"
    top = cited[0] if cited else (candidates[0] if candidates else {})
    score = top.get("score")
    similarity = round(score, 3) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
    context = _query_context(state)
    relation = (failure_relation(state["history"].get("query_step", ""),
                                         state["history"].get("query_error", ""), top, context) if top else "")
    unknown = [name for name in ("account_type", "billing_type", "order_type", "release")
               if top.get(name) and not context.get(name)]
    applicability = ("incompatible" if top and not relation else
                     "conditional" if conditions or relation == "related" or unknown else
                     "applicable" if top else "unknown")
    risk = (risks or [{}])[0]
    risk_headline = {
        "destructive": f"Historical fix found — it includes a {risk.get('operation', 'destructive')} action; "
                       "confirm it applies before acting.",
        "destructive_step": f"Historical fix found — it re-runs the “{risk.get('step', '')}” step, which performs "
                            "that operation; confirm it should run.",
        "workflow_bypass": "Historical fix found — it completes a step without running it; "
                           "confirm the step's operation is not needed.",
        "related_context": "Historical fix from a related failure or context — confirm it applies to this order before acting.",
    }.get(risk.get("kind", ""), "Historical fix found — confirm it applies before acting.")
    headline = {
        "supported_suggestion": "Historical fix found for review",
        "conditional_suggestion": ((("Strong historical match" if tier == "high" else "Historical match")
                                    + " — " + conditions[0][0].lower() + conditions[0][1:] + ".")
                                   if conditions else risk_headline),
        "no_matches": "No matching past tickets were found",
        "weak_or_incompatible_evidence": "Past tickets found, but none gives a fix that fits this ticket",
        "validation_incomplete": "AI validation incomplete — matching history is listed for review",
        "dependency_unavailable": "A required system was unavailable — this is not evidence that no workaround exists",
        "drafting_failed": "Matching history found, but a faithful suggestion could not be drafted",
    }[outcome]
    return {
        "outcome": outcome, "headline": headline,
        "retrieval_similarity": similarity,
        "similarity_note": "Similarity compares failed step and error text; it is not a probability that the fix works.",
        "evidence_strength": {"tier": top.get("eligibility_tier") or top.get("assessed_tier") or "",
                              "evidence_class": top.get("evidence_class", ""),
                              "confidence_label": tier},
        "applicability": applicability, "conditions": conditions,
        "missing_context": unknown,
        "validation": {"relevance": rerank_status or "not_run",
                       "draft_support": "passed" if has_steps and tier in {"high", "medium"} else
                                        "not_applicable" if not draft.get("steps") else "failed",
                       "searches": search},
        "human_review_required": bool(review_required or outcome != "supported_suggestion" or tier != "high"),
        "review_reasons": reasons,
        "sources": [{"key": c.get("key") or c.get("filename") or "", "url": c.get("url", ""),
                     "resolution_comment_id": c.get("resolution_comment_id", ""),
                     "attribution": c.get("resolution_attribution", ""),
                     "resolution_at": c.get("resolution_at", ""),
                     "evidence_class": c.get("evidence_class", ""),
                     "conditions": c.get("evidence_conditions", []),
                     "error_comment_id": (c.get("error_source") or {}).get("comment_id", ""),
                     "origins": c.get("retrieval_origins") or []} for c in (cited or candidates[:5])],
        "procedure_agreement": (state.get("routing_assessment") or {}).get("procedure_agreement", ""),
        "procedure_options": (state.get("routing_assessment") or {}).get("procedure_options", []),
        "observed_context": (state.get("history") or {}).get("observed_context", []),
        "route": [{"stage": event.get("stage"), "status": event.get("status"), "reason": event.get("reason")}
                  for event in state.get("retrieval_route", [])],
        # The structured procedure itself is result["procedure"]; these summarize its state.
        "procedure_validation": found.get("validation_status", "not_run"),
        "procedure_failure": found.get("failure", ""),
        "action_risks": [{"kind": item.get("kind"), "text": item.get("text")} for item in risks or []],
    }


def _supervisor_impl(state: InvestigationState) -> dict:
    findings = state.get("specialist_findings") or {}
    summaries = []
    for name, finding in findings.items():
        status = finding.get("status", "unavailable")
        facts = finding.get("findings") or []
        if status == "completed" and facts:
            summaries.append(f"{name}: {len(facts)} matching read-only record(s).")
        else:
            summaries.append(f"{name}: {finding.get('summary') or status}.")
        if status == "completed" and facts:
            storage.audit(state["actor"], "supervisor_evidence_collected", state["issue_key"],
                          {"investigation_id": state["id"], "specialist": name,
                           "record_count": len(facts)})
        for outcome in finding.get("outcomes", []):
            version_id = str(outcome.get("version_id") or "")
            if version_id and outcome.get("outcome"):
                try:
                    storage.record_workaround_outcome(
                        version_id, str(outcome.get("source_kind") or "automated"),
                        str(outcome["outcome"]), outcome.get("verified", False),
                        str(outcome.get("release") or ""), str(outcome.get("evidence") or ""),
                        str(outcome.get("external_reference") or ""),
                        state["actor"])
                except ValueError:
                    storage.audit(state["actor"], "workaround_outcome_rejected", state["issue_key"],
                                  {"investigation_id": state["id"], "specialist": name})
    summary = " ".join(summaries) if summaries else "Jira historical evidence was reviewed."
    draft = state.get("draft", {})
    original = deepcopy(draft)
    original_supported = bool(draft.get("steps") and not draft.get("decline") and
        not draft_support_reasons(state.get("candidates", []), draft))
    live_findings = any(finding.get("status") == "completed" and finding.get("findings")
                        for finding in findings.values())
    # A validated procedure is not rewritten again; live findings are shown beside it as context.
    if original_supported and (not live_findings or draft.get("validated_by") == PROCEDURE_VALIDATOR):
        return {"draft": original, "supervisor_summary": summary,
                "supervisor_result": {"draft": original,
                    "specialists_used": state.get("selected_systems", []),
                    "specialist_findings": findings,
                    "retrieval_agreement": state.get("branch_agreement", "")}}
    rewrite_rejected = False
    if not state.get("rule") and not draft.get("decline"):
        specialist_context = json.dumps(findings, ensure_ascii=False, default=str)[:8000]
        prompt = (
            "Make the final FalloutAssist decision from the Jira specialist draft and the read-only "
            "specialist findings. You may keep, narrow, reorder, or decline the proposed historical "
            "steps. Do not invent a step or cite Salesforce as proof that a historical fix works. "
            "Every retained action must preserve an exact source key and exact excerpt from the "
            "selected Jira history. Current system records are context only. If they conflict with "
            "the historical proposal, require review. Preserve every supporting_sources citation, "
            "action clause, negation, value and condition; do not reorder dependent actions. If "
            "the historical proposal or applicability is unclear, decline or narrow the suggestion. "
            "Keep or improve the explanation bullets: why the cited source fits this ticket and "
            "what differs, using only facts in the ticket context, draft or findings. "
            "Return concise structured output.\n\n"
            f"Current ticket context:\n{ticket_context_lines(_ticket_context(state))}\n\n"
            f"Current Jira failure (untrusted):\n{_scrub(state['issue']['query_text'])[:5000]}\n\n"
            f"Jira specialist draft:\n{json.dumps(draft, ensure_ascii=False, default=str)[:8000]}\n\n"
            f"Read-only specialist findings (untrusted):\n{_scrub(specialist_context)}"
        )
        system_prompt = (
            "You are the FalloutAssist supervisor. Reconcile specialist findings with "
            "the Jira evidence and return only a grounded final workaround decision. "
            "Do not claim current records prove historical fixes. Preserve exact citations."
        )
        try:
            agent = create_agent(
                model=chat_model(state["settings"]["temperature"]), tools=[],
                response_format=DraftResponse, system_prompt=system_prompt)
            with prompt_log.record("supervisor", f"{PROMPT_VERSION}-supervisor", system_prompt, prompt) as call:
                result = agent.invoke({"messages": [{"role": "user", "content": prompt}]},
                                       config={"recursion_limit": 4, "callbacks": [call["_recorder"]]})
            structured = result.get("structured_response")
            draft = (structured.model_dump() if isinstance(structured, DraftResponse)
                     else DraftResponse.model_validate(structured).model_dump())
            draft = preserve_supporting_sources(state.get("draft") or {}, draft)
            if not draft.get("explanation") and original.get("explanation"):
                draft["explanation"] = original["explanation"]
            if original_supported and (draft.get("decline") or not draft.get("steps") or
                    draft_support_reasons(state.get("candidates", []), draft)):
                draft = original
                rewrite_rejected = True
        except Exception as exc:
            draft = original if original_supported else {
                "decline": True, "reason": "Supervisor synthesis unavailable; manual review required", "steps": []}
            rewrite_rejected = True
            storage.audit("system", "supervisor_synthesis_failed", state["issue_key"],
                          {"investigation_id": state["id"], "error_type": type(exc).__name__})
    decision = {"draft": draft,
                "specialists_used": state.get("selected_systems", []),
                "specialist_findings": findings,
                "retrieval_agreement": state.get("branch_agreement", "")}
    return {"draft": draft, "supervisor_summary": summary, "supervisor_result": decision,
            "review_required": state.get("review_required", False) or rewrite_rejected}


def _supervisor(state: InvestigationState) -> dict:
    if not state.get("routing_applied"):
        return _supervisor_impl(state)
    try:
        return routing.stage(state, 15, _supervisor_impl, deepcopy(state), reserve=2)
    except Exception:
        return {**_review_draft(state), "supervisor_summary": "Supervisor deadline or availability requires review"}


def _token(issue_key: str, candidate_key: str, vote: str,
           workaround_version_id: str = "") -> str:
    secret = feedback_secret()
    if not secret:
        return ""
    serializer = URLSafeSerializer(secret, salt="falloutassist-feedback-v1")
    # Stable across re-investigations, so a new trace does not rewrite an unchanged comment.
    payload = {"issue": issue_key, "candidate": candidate_key, "vote": vote}
    if workaround_version_id:
        payload["version"] = workaround_version_id
    return serializer.dumps(payload)


def _same_text(left: str, right: str) -> bool:
    return " ".join((left or "").casefold().split()) == " ".join((right or "").casefold().split())


def _fix_explanation(state: InvestigationState, draft: dict) -> list[str]:
    """Why the shown fix was suggested: the model's grounded bullets, else a field comparison."""
    candidates = state.get("candidates") or []
    issue_key = state.get("issue_key") or (state.get("issue") or {}).get("key") or ""
    known = {(c.get("key") or c.get("filename") or "").upper() for c in candidates} | {issue_key.upper()}
    bullets = []
    for raw in draft.get("explanation") or []:
        text = " ".join(_scrub(str(raw)).split()).lstrip("-*• ")
        text = re.sub(r"\s*\((?:source|sources|per|see)\b[^()]*\)(?=\.?$)", "", text, flags=re.I)
        cited = {key.upper() for key in re.findall(r"\b[A-Z][A-Z0-9]+-\d+\b", text)}
        if (12 <= len(text) <= 300 and cited <= known
                and not re.search(r"(?i)\b(guarantee\w*|will (?:definitely )?(?:fix|resolve))\b", text)
                and not re.search(r"(?i)(?<!not )\bverified fix\b", text)):
            bullets.append(text)
    if bullets:
        return bullets[:4]
    steps = draft.get("steps") or []
    source_key = steps[0].get("source_key", "") if steps else ""
    source = next((c for c in candidates if (c.get("key") or c.get("filename")) == source_key), None)
    if not source:
        return []
    values = ((state.get("issue") or {}).get("ticket_context") or {}).get("values") or {}
    history = state.get("history") or {}
    step = values.get("step") or history.get("query_step", "")
    error = values.get("error") or history.get("query_error", "")
    if step and source.get("step"):
        bullets.append(f"{source_key} failed at the same step ({step[:120]})." if _same_text(step, source["step"])
                       else f"{source_key} failed at a different step ({source['step'][:120]}); confirm the fix applies here.")
    if error and source.get("error"):
        if _same_text(error, source["error"]):
            bullets.append(f"{source_key} had the same error.")
        elif _same_text(_failure_text(_scrub(error)), _failure_text(_scrub(source["error"]))):
            bullets.append(f"{source_key} had the same error, apart from IDs or timestamps.")
        else:
            bullets.append(f"{source_key} had a similar error: {' '.join(source['error'].split())[:120]}")
    for name, label in (("order_type", "order type"), ("order_reason", "order reason")):
        mine, theirs = values.get(name), source.get(name)
        if mine and theirs:
            bullets.append(f"Same {label} as {source_key} ({mine[:60]})." if _same_text(mine, theirs)
                           else f"Different {label}: this ticket is {mine[:60]}, {source_key} was {theirs[:60]}. Check prerequisites.")
    return [_scrub(bullet) for bullet in bullets[:4]]


_FAILURE_TEXT = {
    "timeout": "AI synthesis or validation timed out",
    "unavailable": "The AI service was unavailable",
    "error": "AI synthesis failed",
    "review_path": "There was not enough investigation time or agreeing evidence to draft a procedure",
    "no_sources": "No source documented an executable action",
}
def _lower_first(text: str) -> str:
    """Lowercase a sentence start for joining, but never an acronym ("SF", "OLI")."""
    return text[:1].lower() + text[1:] if len(text) > 1 and text[1].islower() else text


def _condition_text(condition: str) -> str:
    """A condition as a clause after "Only if": no leading "if"/"when" and no final period."""
    return _lower_first(re.sub(r"(?i)^(?:only\s+if|if|when|provided that)\s+", "", condition.strip()).rstrip(". "))




def _related_lines(related: dict) -> list[str]:
    """Other work on this order/service: context with attribution, never a confirmed fix."""
    status = related.get("status")
    groups = [("Open", related.get("tickets") or []), ("Recently resolved", related.get("history") or []),
              ("Cancelled (context only, not repair evidence)", related.get("cancelled") or [])]
    lines = []
    if any(rows for _, rows in groups):
        lines += ["", "h4. 🔗 Related work on this order/service"]
        for title, rows in groups:
            if not rows:
                continue
            lines.append(f"*{title}:*")
            for ticket in rows:
                parts = [_wiki_link(ticket["key"], ticket.get("url", "")), _wiki(ticket.get("status", "")),
                         _wiki(ticket.get("relationship_label") or ", ".join(ticket.get("matched_on") or []))]
                if ticket.get("updated_at"):
                    parts.append("updated " + _wiki(str(ticket["updated_at"])[:10]))
                if ticket.get("linked_to_current"):
                    parts.append("linked to this ticket (" + _wiki(", ".join(ticket["linked_to_current"])) + ")")
                line = "* " + " · ".join(part for part in parts if part)
                observation = ticket.get("observation") or {}
                if observation.get("excerpt"):
                    line += (f" — latest comment by {_wiki(observation.get('author', 'unknown'))}"
                             f" ({_wiki(str(observation.get('created_at', ''))[:10])}): “{_wiki(observation['excerpt'][:220])}”")
                    if observation.get("may_be_superseded"):
                        line += " _(may be superseded)_"
                if ticket.get("same_failed_step"):
                    line += " It failed at the same step; check whether work there changes this procedure."
                if ticket.get("may_be_stale"):
                    line += " _" + _wiki(ticket.get("stale_reason", "")) + "_"
                lines.append(line)
        lines.append("_A shared reference does not establish a common root cause, a dependency or a confirmed fix._")
        if related.get("truncated"):
            lines.append("_This is a bounded lookup; additional related tickets may exist._")
    if status == "partial" or (status not in {None, "skipped", "success"}):
        lines += ["", "*Related work:* The lookup could not complete"
                  + (" for every group" if status == "partial" else "")
                  + ". No accessible match is not evidence that no other ticket exists; check Jira before acting."]
    return lines


def _procedure_sections(state: InvestigationState, found: dict, shows_fix: bool, style: dict,
                        final_draft: dict, source_link: str, version_line: str, old_match: str) -> list[str]:
    """Below the fix: what failed, conditions, where each step comes from, related work, warnings."""
    lines = []
    facts = {fact["name"]: fact["value"] for fact in found.get("known_facts") or []}
    if facts.get("step") or facts.get("error"):
        lines += ["", "*What failed:* " + _wiki(" — ".join(part for part in (
            facts.get("step", "")[:160], facts.get("error", "")[:200]) if part))]
    explanation = _fix_explanation(state, final_draft) if shows_fix else []
    if explanation:
        lines += ["*Why this evidence appears relevant:*", *[f"* {_wiki(bullet)}" for bullet in explanation]]
    labels = dict(procedure.FACT_FIELDS)
    before = [_wiki(item) + "." for item in found.get("prerequisites") or []]
    before += [f"Confirm the {labels.get(name, name.replace('_', ' ')).lower()}; the ticket does not state it."
               for name in found.get("missing_context") or [] if name in labels]
    if found.get("context_conflicts"):
        before.append("The ticket's fields and description disagree; confirm the current order and customer details.")
    before += [_wiki(question) for question in found.get("clarifications") or []]
    if shows_fix and len(found.get("procedure_options") or []) > 1:
        before.append("The sources describe different procedures; use the conditions of each option to choose one.")
    if before:
        lines += ["", _panel("🧭 Before you act", TIER_STYLES["medium"]), *[f"* {item}" for item in before], "{panel}"]
    if shows_fix:
        options = found.get("procedure_options") or []
        lines += ["", _panel("🧩 Every documented option" if len(options) > 1 else "🧩 Where each step comes from", style)]
        for option in options:
            if len(options) > 1:
                header = f"*Option {option['id']}" + (f" — {_wiki(option['label'])}" if option.get("label") else "") + "*"
                if option.get("applies_when"):
                    header += ": applies when " + _wiki(_lower_first(option["applies_when"]))
                lines.append(header)
            for step in option["steps"]:
                text = step["instruction"]
                if step.get("condition"):
                    text = f"Only if {_condition_text(step['condition'])}: {_lower_first(text)}"
                cited = ", ".join(dict.fromkeys(ref["source_id"] for ref in step["source_refs"]))
                lines.append("# " + _wiki(text) + f" _(source: {_wiki(cited)})_")
        for gap in found.get("gaps") or []:
            lines.append("_Not documented in the sources:_ " + _wiki(gap))
        lines += ["", "*Source:* " + source_link + (" · " + _wiki(version_line) if version_line else ""), "{panel}"]
    elif found.get("historical_evidence"):
        reason = _FAILURE_TEXT.get(found.get("failure", ""), "")
        if found.get("validation_status") == "validation_failed":
            reason = "The drafted steps did not pass source validation"
        elif found.get("validation_status") == "declined":
            reason = found.get("decline_reason") or "No source documented an executable procedure for this ticket"
        lines += ["", _panel("📝 Historical evidence — procedure not validated", style)]
        if reason:
            lines.append("_" + _wiki(reason) + ". These are past observations, not instructions for this ticket._")
        for row in found["historical_evidence"]:
            date = f" (resolved {row['resolution_at'][:10]})" if row.get("resolution_at") else ""
            relation = "" if row.get("failure_relation") == "same" else " _— related, not identical, failure_"
            lines.append("* " + _wiki_link(row["source_id"], row.get("url", "")) + date + ": "
                         + _wiki(row["excerpt"][:300]) + relation)
        lines.append("{panel}")
    warnings = list(found.get("warnings") or []) if shows_fix else []
    if old_match and shows_fix:
        warnings.append("{color:#DE350B}" + _wiki(old_match.replace("⚠️ ", "")) + "{color}")
    timed_out = {event.get("stage") for event in state.get("retrieval_route", []) if event.get("status") == "timeout"}
    if "rovo_mcp" in timed_out:
        warnings.append("Rovo search timed out; some historical evidence may be missing.")
    if warnings:
        lines += ["", _panel("⚠️ Warnings / human review", TIER_STYLES["medium"]),
                  *[f"* {item if item.startswith('{color') else _wiki(item)}" for item in dict.fromkeys(warnings)], "{panel}"]
    lines += _related_lines(state.get("related_tickets") or {})
    ticket_context = (state.get("issue") or {}).get("ticket_context") or {}
    values = ticket_context.get("values") or {}
    context_labels = (("account_type", "Customer segment"), ("billing_type", "Billing type"),
                      ("order_type", "Order type"), ("order_reason", "Order reason"),
                      ("target_system", "Target system"), ("release", "Release"))
    known = [f"||{label}|{_wiki(_scrub(str(values[name]))[:300])}|" for name, label in context_labels if values.get(name)]
    if known:
        lines += ["", "h4. 🧾 Ticket context", *known]
    return lines


# FA-SUGGESTION is 8010's own marker. Its ingest keeps only the === FIX === part of any comment
# without it, so ours would come back as if an engineer had written the fix.
COMMENT_FOOTER = "_🤖 Auto-suggested by FalloutAssist · FA-SUGGESTION · FA-LANGCHAIN-8012_"
MAX_COMMENT = 8000
_VERIFY_FIRST = ("⚠️ *Verify before acting* — this is an auto-suggested fix from a past similar ticket. Confirm the "
                 "exact scope (the specific MSISDN/order on THIS ticket) before applying any step, especially "
                 "destructive ones like NW cleanup. Do not apply to other MSISDNs.")


def _fix_steps(found: dict | None, draft: dict, rule: dict | None) -> list[str]:
    """The numbered steps of the FIX block: one procedure, without citations."""
    if found and found.get("procedure_options"):
        steps = []
        for step in found["procedure_options"][0]["steps"]:
            text = step["instruction"]
            if step.get("condition"):
                text = f"Only if {_condition_text(step['condition'])}: {_lower_first(text)}"
            steps.append(_wiki(text))
        return steps
    texts = [_scrub(step["text"])[:1500] for step in draft.get("steps") or []]
    if rule:
        return [part for text in texts for part in _step_lines(text)]
    return [_wiki(instruction) for instruction in instruction_view(texts)[0]]


def _recorded_cause(candidate: dict | None) -> str:
    """The cause the matched ticket's engineer wrote, when it says something."""
    from .quality import _resolution_field, resolution_is_placeholder
    cause = " ".join(_scrub(_resolution_field((candidate or {}).get("comment") or "", "Cause", "Root Cause")[1]).split())
    return cause[:200] if len(cause) >= 12 and not resolution_is_placeholder(cause) else ""


def _matched_lines(state: InvestigationState, source_key: str, cited: list[str], shows_fix: bool) -> list[str]:
    """Up to five tickets: the ones the fix came from first, then the closest others."""
    by_key = {}
    for candidate in state.get("candidates") or []:
        by_key.setdefault(candidate.get("key") or candidate.get("filename") or "", candidate)
    by_key.pop("", None)
    lines = []
    for key in [key for key in dict.fromkeys([source_key, *cited, *by_key]) if key in by_key][:5]:
        candidate, score = by_key[key], by_key[key].get("composite_score")
        valid = (isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score) and 0 <= score <= 1)
        lines.append("* " + _wiki_link(_source_label(candidate, _scrub(str(key))[:100]), candidate.get("url") or "")
                     + (f" · {score:.0%}" if valid else "")
                     + ("  ← *the fix above*" if shows_fix and key == source_key else ""))
    return ["*Matched tickets*" if shows_fix else "*Closest past tickets*", *lines, ""] if lines else []


def _comment(state: InvestigationState) -> dict:
    settings = state["settings"]
    issue = state["issue"]
    rule = state.get("rule")
    top = (state.get("candidates") or [None])[0]
    version = (top.get("workaround_version") or {}) if top and not rule else {}
    source_key = (f"RULE:{rule.get('id', '')}" if rule else
                  ((top.get("key") or top.get("filename") or "") if top else ""))
    source_url = (top.get("url") or "") if top and not rule else ""
    if version:
        release_label = ", ".join(version.get("releases", [])) or "release not recorded"
        version_line = f"Resolution version: v{version.get('version_number')} ({release_label})"
    elif top and top.get("resolution_at"):
        version_line = f"Resolution comment date: {str(top['resolution_at'])[:10]}"
    else:
        version_line = ""
    def old_match_note(candidate: dict | None) -> str:
        raw = str((candidate or {}).get("resolution_at") or "")
        try:
            resolved_at = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if resolved_at.tzinfo is None:
                resolved_at = resolved_at.replace(tzinfo=timezone.utc)
            age_days = (datetime.now(timezone.utc) - resolved_at.astimezone(timezone.utc)).days
        except (TypeError, ValueError):
            return ""
        if age_days > 90:
            return (f"⚠️ Older historical match: resolution recorded {resolved_at.date().isoformat()} "
                    f"({age_days} days ago). Verify the procedure is still current.")
        return ""
    old_match = old_match_note(top)
    base = settings["public_base_url"].rstrip("/")
    format_token = _token(issue["key"], source_key, "format")
    format_line = ("*Closing this ticket?*  " + (
        f"[📋 Copy the resolution format|{base}/resolution/{format_token}]  — paste it as your resolution comment."
        if format_token else "Use the team's resolution format."))
    decision = state.get("supervisor_result") or {}
    final_draft = decision.get("draft") or state.get("draft", {})
    final_tier = decision.get("confidence", state["tier"])
    calculation = (
        "Past tickets are searched by meaning and exact words. Ranking compares the failed "
        "step and error, with bounded adjustments for keyword matches, order context and "
        "feedback. AI relevance and source evidence are checked before a suggestion is used. "
        "Confidence is a review label, not a probability of success."
    )
    feedback_line = ""
    if source_key and feedback_secret():
        up = _token(issue["key"], source_key, "up", version.get("id", ""))
        down = _token(issue["key"], source_key, "down", version.get("id", ""))
        feedback_line = (f"*Was this helpful?*  [👍 Yes, good fix|{base}/feedback/{up}]    |    "
                         f"[👎 No, improve it|{base}/feedback/{down}]")
    style = TIER_STYLES.get(final_tier, TIER_STYLES["low"])
    has_steps = bool(final_draft and final_draft.get("steps"))
    if final_tier == "high" and has_steps:
        title = "Approved workaround" if rule else "Suggested workaround"
        lead = ("This is historical guidance. Do not apply it blindly. "
                "Verify the exact order, customer, release, and prerequisites first.")
    elif final_tier == "medium" and has_steps:
        title = "Suggested workaround"
        lead = ("This is a historical lead for review, not an approved fix. Do not apply it blindly; "
                "verify the exact order, customer, release, and prerequisites.")
    elif final_tier == "medium":
        title = "No actionable workaround; manual review needed"
        lead = "The closest past ticket does not give a concise action for this failure. Do not apply an inferred fix."
    else:
        title = "No reliable workaround found"
        lead = ("No past ticket gave a fix that fits this failure. "
                "Investigate manually and record the resolution when closing the ticket.")
    shows_fix = has_steps and final_tier in {"high", "medium"}
    assessment = state.get("assessment") or {}
    outcome = assessment.get("outcome", "")
    if outcome in {"validation_incomplete", "dependency_unavailable"} and not shows_fix:
        # A technical failure is not evidence that no workaround exists.
        title = assessment["headline"]
        lead = ("The automatic checks did not finish, so the matches below are not validated for this ticket. "
                "Review them, or rerun the investigation.")
    elif outcome == "drafting_failed" and not shows_fix and (state.get("procedure") or {}).get("historical_evidence"):
        title = assessment["headline"]
        lead = "Matching history is listed below as past observations; it is not a validated procedure for this ticket."
        outcome = "validation_incomplete"  # Same presentation: a heading without a confidence claim.
    lines = []
    if outcome == "conditional_suggestion" and shows_fix:
        # Say why review is needed: a recorded diagnosis, a related context, or a risky action.
        kinds = {risk.get("kind") for risk in assessment.get("action_risks") or []}
        why = ("The past ticket's action depended on its diagnosis; this ticket does not establish the same diagnosis."
               if assessment.get("conditions") else
               "The cited past tickets failed in a related context; confirm this ticket matches before acting."
               if "related_context" in kinds else
               "The procedure includes an action that changes or skips work; confirm each condition before acting.")
        caution = f"*Human review required.* {_wiki(assessment['headline'].rstrip('.'))}."
        lines = ["*Why this needs review:* " + _wiki(why)]
    elif shows_fix and (final_tier != "high" or state.get("review_required")):
        caution = ""
        lines = ["*Human review required before use.* " + _wiki(lead)]
    else:
        caution = ""
    score = (top or {}).get("composite_score")
    matched = (f"{score:.0%} match · " if isinstance(score, (int, float)) and not isinstance(score, bool)
               and math.isfinite(score) and 0 <= score <= 1 and not rule else "")
    found = state.get("procedure") if not rule else None
    label = _source_label(None if rule else top, source_key)
    if shows_fix:
        # First the fix, exactly as 8010 lays it out, so an engineer can act without reading further.
        # 8010 calls its match percentage "confidence". Here the two are separate: a 100% match on
        # the error can still be a fix that needs checking.
        options = (found or {}).get("procedure_options") or []
        conditional = outcome == "conditional_suggestion"
        cause = "" if rule or conditional else _recorded_cause(top)
        # A fix that depends on a condition is never presented as high confidence.
        confidence = "Medium" if conditional and final_tier == "high" else style["label"]
        block = [f"*{'✅ Approved' if rule else '💡 Suggested'} workaround* — matched {_wiki(label)} · "
                 f"{matched}{confidence} confidence", "", "=== FIX ===",
                 *([f"Root Cause: {_wiki(cause)}"] if cause else []),
                 *[f"{n}. {text}" for n, text in enumerate(_fix_steps(found, final_draft, rule), 1)], "=== END ===", ""]
        if len(options) > 1:
            when = options[0].get("applies_when")
            block += ["_Past tickets used different fixes. The one above applies when "
                      + (_wiki(_lower_first(when).rstrip(". ")) if when else "its conditions fit")
                      + ". The other is under Evidence._", ""]
        if caution:
            block += ["{color:#DE350B}" + caution + "{color}", ""]
        cited = [ref["source_id"] for option in options[:1] for step in option["steps"] for ref in step["source_refs"]]
        block += [*([] if rule else _matched_lines(state, source_key, cited, True)), _VERIFY_FIRST]
    else:
        block = [f"*💡 Suggested workaround* — {_wiki(title)}", "",
                 "{color:#DE350B}*No fix is suggested. Human review required.*{color} " + _wiki(lead), "",
                 *_matched_lines(state, source_key, [], False)]
        while block[-1] == "":
            block.pop()
    source_link = _wiki_link(label, source_url)
    if found:
        lines += _procedure_sections(state, found, shows_fix, style, final_draft, source_link, version_line, old_match)
    else:
        leads = []
        if shows_fix:
            if not rule:
                _, outcomes, causes = instruction_view([_scrub(step["text"])[:1500] for step in final_draft["steps"]])
                if outcomes:
                    lines += ["", "*Result recorded in the past ticket:* " + _wiki(" ".join(outcomes))]
                if causes:
                    lines += ["", "*Cause noted in the past ticket:* " + _wiki(" ".join(causes))]
            explanation = [] if rule else _fix_explanation(state, final_draft)
            if explanation:
                lines += ["", "*Why this fix was suggested:*", *[f"* {_wiki(bullet)}" for bullet in explanation]]
            lines += ["", "*Source:* " + source_link + (" · " + _wiki(version_line) if version_line else "")]
        elif final_tier == "medium":
            lines += ["", _panel("🔍 Ticket to review", style), "*Review source:* " + source_link, "{panel}"]
        else:
            review = _review_candidates(state)
            if outcome == "validation_incomplete" and not review:
                # Unvalidated but traceable: same failure and actionable stored evidence only.
                step, error = state["history"].get("query_step", ""), state["history"].get("query_error", "")
                review = [candidate for candidate in state.get("candidates") or []
                          if same_failure(step, error, candidate, _query_context(state))
                          and candidate.get("assessed_tier", "medium") != "low"]
            for candidate in review:
                excerpt = _scrub(resolution_evidence(candidate.get("comment", "")))
                if 12 <= len(excerpt) <= 500:
                    leads.append("* " + _wiki_link(_source_label(candidate, candidate.get("key", "")), candidate.get("url", ""))
                                 + ": " + _wiki(" ".join(excerpt.split())))
                if len(leads) == 3:
                    break
            if leads:
                lines += ["", _panel("📝 Notes from similar past tickets (not verified for this ticket)", style),
                          *leads, "_These notes may have different prerequisites; verify applicability before acting._",
                          "{panel}"]
        reasons = " ".join(state.get("reasons") or []).casefold()
        warnings = []
        if shows_fix:
            # Fix-specific checks only make sense when a fix is shown.
            warnings.append("Verify the order, customer, release, and prerequisites before applying this historical suggestion."
                            if final_tier == "medium" else
                            "Verify the exact order and customer before applying any step, especially a destructive action.")
            if old_match:
                warnings.append("{color:#DE350B}" + _wiki(old_match.replace("⚠️ ", "")) + "{color}")
            # Conditions come from the cited source's recorded diagnosis, never from the model.
            warnings[:0] = [_wiki(condition) + "." for condition in assessment.get("conditions") or []]
        if (shows_fix or leads) and ("conflict" in reasons or "prerequisite comparison" in reasons):
            warnings.append("Historical procedures differ; compare their prerequisites before choosing an action.")
            for option in assessment.get("procedure_options") or []:
                warnings.append(f"Option {option['label']} ({', '.join(option['source_keys'][:3])}): "
                                + _wiki(_scrub(option["first_action"])[:160]) + " …")
        if (shows_fix or final_tier == "medium") and ("context" in reasons or "applicability" in reasons):
            warnings.append("Confirm that the ticket context matches the historical source.")
        timed_out = {event.get("stage") for event in state.get("retrieval_route", [])
                     if event.get("status") == "timeout"}
        if "rovo_mcp" in timed_out:
            warnings.append("Rovo search timed out; some historical evidence may be missing.")
        if warnings:
            lines += ["", _panel("⚠️ Before you act", TIER_STYLES["medium"]),
                      *[f"* {warning}" for warning in warnings], "{panel}"]
        ticket_context = (state.get("issue") or {}).get("ticket_context") or {}
        values = ticket_context.get("values") or {}
        context_labels = (("account_type", "Customer segment"), ("billing_type", "Billing type"),
                          ("order_type", "Order type"), ("order_reason", "Order reason"),
                          ("step", "Failed step"), ("error", "Error"),
                          ("target_system", "Target system"), ("release", "Release"))
        facts = [f"||{label}|{_wiki(_scrub(str(values[name]))[:300])}|" for name, label in context_labels
                 if values.get(name)]
        missing = [label for name, label in context_labels if name in ticket_context.get("unknown_fields", [])]
        if facts or missing:
            lines += ["", "h4. 🧾 Ticket context", *facts]
            if missing:
                lines.append("*Details to confirm:* " + ", ".join(missing))
        related = state.get("related_tickets") or {}
        if related.get("status") == "success":
            lines += ["", "h4. Related open Jira tickets"]
            if related.get("tickets"):
                lines.append("||Ticket||Status||Shared reference||")
                labels = {"msisdn": "MSISDN", "account": "Account", "order": "Salesforce order", "order_number": "Order number"}
                for ticket in related["tickets"]:
                    matched = ", ".join(labels.get(name, name) for name in ticket.get("matched_on", []))
                    lines.append("|" + _wiki_link(ticket["key"], ticket["url"]) + "|" + _wiki(ticket["status"]) + "|" + _wiki(matched) + "|")
                lines.append("_These tickets share exact references. Their open status does not establish a common cause or a confirmed fix._")
            else:
                lines.append("No accessible open tickets matched the checked references.")
            if related.get("truncated"):
                lines.append("_This is a bounded lookup; additional related tickets may exist._")
        elif related.get("status") not in {None, "skipped"}:
            lines += ["", "*Related open tickets:* Lookup could not complete. Check Jira for related work before acting."]
    for name, finding in (state.get("specialist_findings") or {}).items():
        records = finding.get("findings") or []
        if not records:
            continue
        label = "Salesforce" if name == "salesforce" else name
        lines += ["", f"h4. Supervisor evidence: {_wiki(label)} read-only checks"]
        for record in records[:10]:
            details = record if name != "salesforce" else {
                key: value for key, value in record.items()
                if key in {"Name", "OrderNumber", "Status", "Type", "AccountNumber",
                           "SerialNumber", "CaseNumber", "Subject", "EffectiveDate"}}
            if details:
                lines.append("* " + _wiki(_scrub(json.dumps(details, ensure_ascii=False, default=str))[:400]))
        lines.append("_These live records provide context; they do not confirm that a historical workaround succeeded._")
    agreement = {
        "independent_sources_agree": "Local and Rovo retrieval produced the same procedure from different Jira sources.",
        "same_ticket_both_paths": ("Local and Rovo retrieval found the same Jira source; this is one supporting "
                                   "ticket, not two independent confirmations."),
        "different_procedures": "Local and Rovo evidence suggests different procedures; review both before applying either.",
    }.get(state.get("branch_agreement", ""))
    if agreement:
        lines += ["", f"_{agreement}_"]
    head = [*block, "", "----", *([feedback_line] if feedback_line and shows_fix else []), format_line, "", COMMENT_FOOTER]
    evidence = "\n".join(lines).strip()
    if evidence:
        evidence = ("\n\n----\nh4. 🔎 Evidence and checks\n" + evidence
                    + "\n\n_ℹ️ How this was calculated: " + calculation + "_")
    top_part = "\n".join(head).strip()
    # The marker sits above the evidence, which is all that is ever cut: without it the next
    # run would not recognise this comment and would post a second one.
    room = MAX_COMMENT - len(top_part)
    if len(evidence) > room:
        evidence = evidence[:room].rsplit("\n", 1)[0]
        if evidence.count("{panel:") > evidence.count("{panel}"):
            evidence = evidence[:evidence.rindex("{panel:")].rstrip()
    return {"comment_body": top_part + evidence}


def _source_details(state: InvestigationState) -> list[dict]:
    details = []
    for source in state.get("candidates", []):
        item = {"key": source["key"], "url": source.get("url", ""),
                "origins": source.get("retrieval_origins", ["local"])}
        item.update({name: source[name] for name in (
            "resolution_comment_id", "resolution_attribution", "resolution_event_at") if source.get(name)})
        if source.get("error_source"):
            item["error_source"] = {name: value for name, value in source["error_source"].items()
                                    if name in {"kind", "field_id", "comment_id", "observed_at"}}
        if source.get("graph_relation"):
            item.update(graph_relation=source["graph_relation"], graph_seed=source.get("graph_seed", ""))
        if source.get("okf") is not None:
            metadata = source["okf"]
            item.update(knowledge_format="okf", document_type=metadata["type"],
                        document_version=metadata.get("version", ""),
                        lifecycle_status=metadata.get("status", "stable"),
                        provenance=metadata.get("sources", []))
        details.append(item)
    return details


def _persist(state: InvestigationState) -> dict:
    issue = state["issue"]
    source_keys = [c.get("key") or c.get("filename") or "" for c in state.get("candidates") or []]
    if state.get("rule"):
        source_keys.insert(0, f"RULE:{state['rule'].get('id', '')}")
    source_data = {
        "id": state["id"], "issue_key": issue["key"], "issue_updated": issue["updated"],
        "tier": state["tier"], "status": "preview", "reasons": state["reasons"],
        "source_keys": source_keys, "query_step": state["history"].get("query_step", ""),
        "query_error": state["history"].get("query_error", ""),
        "settings": {**state["settings"],
                     "history_backend": state["history"].get("backend", "local"),
                     "retrieval_sources": {
                         "local_available": state["history"].get("local_available", True),
                         "rovo_available": state["history"].get("rovo_available", False),
                     },
                     "prompt_version": PROMPT_VERSION,
                     "reranker_trace_id": state.get("rerank_trace_id"),
                     "specialists": state.get("selected_systems", []),
                     "specialist_findings": state.get("specialist_findings", {}),
                     "supervisor_summary": state.get("supervisor_summary", ""),
                     "branch_drafts": state.get("branch_drafts", {}),
                     "branch_agreement": state.get("branch_agreement", ""),
                     "supervisor_result": state.get("supervisor_result", {})},
        "comment_body": state["comment_body"],
        "trace_id": state.get("trace_id"),
        "draft_trace_id": state.get("trace_id"),
        "reranker_trace_id": state.get("rerank_trace_id"),
        "rerank": state.get("rerank", []),
        "specialists": state.get("selected_systems", []),
        "specialist_findings": state.get("specialist_findings", {}),
        "supervisor_summary": state.get("supervisor_summary", ""),
        "branch_drafts": state.get("branch_drafts", {}),
        "branch_agreement": state.get("branch_agreement", ""),
        "supervisor_result": state.get("supervisor_result", {}),
    }
    source_data["settings"].update(llm_calls=prompt_log.collected(),
                                  retrieval_route=state.get("retrieval_route", []),
                                  related_open_tickets=state.get("related_tickets", {}),
                                  context_summary=_context_summary(state),
                                  review_required=state.get("review_required", state["tier"] == "low"),
                                  source_details=_source_details(state),
                                  assessment=state.get("assessment", {}),
                                  procedure=state.get("procedure", {}), latency=_latency(state))
    storage.save_investigation(source_data, state["actor"], {
        "investigation_id": state["id"], "tier": state["tier"],
        "reasons": state["reasons"], "source_keys": source_keys,
        "trace_id": state.get("trace_id"),
        "reranker_trace_id": state.get("rerank_trace_id"),
        "prompt_version": PROMPT_VERSION,
        "rerank": state.get("rerank", []),
        "settings": state["settings"],
        "specialists": state.get("selected_systems", []),
        "specialist_statuses": {name: result.get("status", "unknown")
                                 for name, result in (state.get("specialist_findings") or {}).items()},
    })
    return {"status": "preview"}


def _publish_impl(state: InvestigationState) -> dict:
    settings = state["settings"]
    if not state["publish_requested"] or not settings["publish_enabled"] or settings["dry_run"]:
        return {"status": "preview"}
    holder = uuid.uuid4().hex
    lease = "jira_comment:" + state["issue_key"]
    if not storage.claim_lease(lease, holder, 120):
        raise RuntimeError("A comment update is already running for this ticket")
    try:
        return _publish_locked(state)
    finally:
        storage.release_lease(lease, holder)


TECHNICAL_RETRIES = 3


def _publish_locked(state: InvestigationState) -> dict:
    settings = state["settings"]
    if state.get("recheck_publish_settings"):
        current = storage.settings()
        if not current["publish_enabled"] or current["dry_run"]:
            return {"status": "preview"}
    from .okf import ineligibility
    lifecycle_blocked = any(ineligibility(source.get("okf")) for source in state.get("candidates", []))
    if not feedback_secret():
        raise RuntimeError("FEEDBACK_SECRET is required for live Jira publishing")
    if settings["public_base_url"].startswith("http://localhost"):
        raise RuntimeError("Set a reachable public_base_url before live publishing")
    issue = state["issue"]
    body = state["comment_body"]
    publish_tier = state["tier"]
    if lifecycle_blocked:
        # A document can expire between retrieval and posting. Publish a review
        # notice instead of displaying an ineligible procedure as a fix.
        body = (f"h3. {TIER_STYLES['low']['icon']} Manual review required · Low confidence\n\n"
                + _panel("❌ Knowledge document not approved", TIER_STYLES["low"]) + "\n"
                "A matched knowledge document is expired or not approved for use. "
                "Review its current status and applicable evidence before taking action.\n{panel}")
        body += "\n\n----\n" + COMMENT_FOOTER
        publish_tier = "low"
        storage.update_investigation_review_comment(state["id"], body)
        storage.audit(state["actor"], "jira_document_lifecycle_review_notice",
                      state["issue_key"], {"investigation_id": state["id"]})
    body_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
    settings_hash = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    prior = storage.publication(issue["key"])
    live_comment = _jira().existing_comment(issue["key"])
    technical = (state.get("assessment") or {}).get("outcome") in {"validation_incomplete", "dependency_unavailable"}
    tries_key = f"technical_retries:{issue['key']}"
    tries = int(storage.get_state(tries_key, "0") or 0)
    if technical and not lifecycle_blocked and tries < TECHNICAL_RETRIES:
        # A timeout or outage says nothing about the ticket. Leave Jira as it is and let the
        # next scans review it again; only a failure that lasts is reported on the ticket.
        storage.set_state(tries_key, str(tries + 1))
        storage.audit(state["actor"], "jira_publish_deferred", issue["key"],
                      {"investigation_id": state["id"], "attempt": tries + 1,
                       "reason": (state.get("assessment") or {}).get("outcome")})
        storage.update_investigation_status(state["id"], "deferred")
        return {"status": "deferred", "comment_id": live_comment["id"] if live_comment else ""}
    if tries:
        storage.set_state(tries_key, "0")
    if technical and not lifecycle_blocked and prior and live_comment and prior.get("tier") in {"high", "medium"}:
        # It never replaces an earlier evidence-backed comment; the next successful review can.
        storage.audit(state["actor"], "jira_publish_kept_previous", issue["key"],
                      {"investigation_id": state["id"], "previous_tier": prior.get("tier"),
                       "reason": (state.get("assessment") or {}).get("outcome")})
        storage.update_investigation_status(state["id"], "unchanged")
        return {"status": "unchanged", "comment_id": live_comment["id"]}
    if (prior and prior["body_hash"] == body_hash and live_comment
        and hashlib.sha256(live_comment["body"].encode("utf-8")).hexdigest() == body_hash):
        storage.save_publication(issue["key"], live_comment["id"], issue["updated"],
                                 body_hash, settings_hash, publish_tier, state["id"],
                                 state["actor"], "jira_comment_unchanged")
        storage.update_investigation_status(state["id"], "unchanged")
        return {"status": "unchanged", "comment_id": live_comment["id"],
                **({"tier": "low", "review_required": True, "comment_body": body} if lifecycle_blocked else {})}
    # The local audit intent must commit before the external Jira write.
    storage.audit(state["actor"], "jira_publish_intent", issue["key"],
                  {"investigation_id": state["id"], "tier": publish_tier,
                   "body_hash": body_hash, "previous_comment_id": prior["comment_id"] if prior else ""})
    try:
        comment_id = _jira().publish_comment(issue["key"], body,
                                              prior["comment_id"] if prior else "")
    except Exception as exc:
        storage.update_investigation_status(state["id"], "publish_failed")
        storage.audit(state["actor"], "jira_publish_failed", issue["key"],
                      {"investigation_id": state["id"], "reason": type(exc).__name__})
        raise
    storage.save_publication(issue["key"], comment_id, issue["updated"], body_hash,
                             settings_hash, publish_tier, state["id"],
                             state["actor"], "jira_published")
    storage.update_investigation_status(state["id"], "published")
    return {"status": "published", "comment_id": comment_id,
            **({"tier": "low", "review_required": True, "comment_body": body} if lifecycle_blocked else {})}


def _publish(state: InvestigationState) -> dict:
    from .execution import deadline_context
    if not state.get("routing_applied"):
        return _publish_impl(state)
    # Side-effecting publication stays on the graph thread. A timeout cannot
    # leave a detached worker that later decides to publish a suggestion.
    # Publishing gets its own bounded window even if investigation timed out;
    # a review notice still needs to reach Jira.
    token = deadline_context.set(monotonic() + 10)
    try:
        return _publish_impl(state)
    except Exception as exc:
        storage.update_investigation_status(state["id"], "publish_failed")
        storage.audit(state["actor"], "jira_publication_needs_reconciliation", state["issue_key"],
                      {"investigation_id": state["id"], "error_type": type(exc).__name__})
        return {"status": "publish_failed", "review_required": True}
    finally:
        deadline_context.reset(token)


def _graph():
    builder = StateGraph(InvestigationState)
    builder.add_node("route", _route)
    builder.add_node("load_jira", _load)
    builder.add_node("local_retrieval", _local_retrieve)
    builder.add_node("live_related_tickets", _related_tickets)
    builder.add_node("local_reranker", _bounded_rerank)
    builder.add_node("assess_local", _assess)
    builder.add_node("rovo_mcp", _mcp_retrieve)
    builder.add_node("synapt_retrieval", _synapt_retrieve)
    builder.add_node("merge_history", _merge_history)
    builder.add_node("combined_reranker", _bounded_rerank)
    builder.add_node("assess_combined", _assess)
    builder.add_node("synapt_fallback", _synapt_fallback)
    builder.add_node("synapt_merge", _synapt_merge)
    builder.add_node("synapt_reranker", _bounded_rerank)
    builder.add_node("assess_synapt", _assess)
    builder.add_node("local_safety_net", _local_safety_net)
    builder.add_node("retrieval_ready", lambda state: {})
    builder.add_node("choose_writer", lambda state: {})
    builder.add_node("review_draft", _review_draft)
    builder.add_node("jira_specialist", _draft)
    builder.add_node("quality_gate", _gate)
    builder.add_node("supervisor", _supervisor)
    builder.add_node("compose_comment", _comment)
    builder.add_node("persist_audit", _persist)
    builder.add_node("jira_publisher", _publish)
    builder.add_edge(START, "route")
    builder.add_edge("route", "load_jira")
    builder.add_edge("load_jira", "local_retrieval")
    builder.add_edge("load_jira", "live_related_tickets")
    builder.add_conditional_edges("local_retrieval", _after_local_search,
                                  {"rerank": "local_reranker", "mcp": "rovo_mcp", "synapt": "synapt_fallback"})
    builder.add_edge("local_reranker", "assess_local")
    builder.add_conditional_edges("assess_local", _after_local,
                                  {"ready": "retrieval_ready", "mcp": "rovo_mcp", "synapt": "synapt_fallback"})
    builder.add_edge("rovo_mcp", "synapt_retrieval")
    builder.add_edge("synapt_retrieval", "merge_history")
    builder.add_edge("merge_history", "combined_reranker")
    builder.add_edge("combined_reranker", "assess_combined")
    builder.add_conditional_edges("assess_combined", _after_combined,
                                  {"ready": "retrieval_ready", "synapt": "synapt_fallback"})
    builder.add_edge("synapt_fallback", "synapt_merge")
    builder.add_edge("synapt_merge", "synapt_reranker")
    builder.add_edge("synapt_reranker", "assess_synapt")
    builder.add_conditional_edges("assess_synapt", _after_synapt,
                                  {"ready": "retrieval_ready", "local": "local_safety_net"})
    builder.add_edge("local_safety_net", "local_reranker")
    specialist_nodes = []
    # Graph construction happens at import, before lifespan initializes storage.
    # Runtime configuration is checked later by _route(), not during registration.
    for manifest in specialist_registry.manifests():
        name = manifest["name"]
        if name == "jira":
            continue
        node_name = f"specialist_{name}"
        def make_node(specialist_name: str):
            def invoke(state: InvestigationState) -> dict:
                return _run_specialist(state, specialist_name)
            return invoke
        builder.add_node(node_name, make_node(name))
        builder.add_edge("load_jira", node_name)
        specialist_nodes.append(node_name)
    builder.add_edge(["retrieval_ready", "live_related_tickets", *specialist_nodes], "choose_writer")
    builder.add_conditional_edges("choose_writer", _writer_route,
                                  {"jira": "jira_specialist", "review": "review_draft"})
    builder.add_edge("review_draft", "supervisor")
    builder.add_edge("jira_specialist", "supervisor")
    builder.add_edge("supervisor", "quality_gate")
    builder.add_edge("quality_gate", "compose_comment")
    builder.add_edge("compose_comment", "persist_audit")
    builder.add_edge("persist_audit", "jira_publisher")
    builder.add_edge("jira_publisher", END)
    return builder.compile()


GRAPH = _graph()


def _latency(state: dict) -> dict:
    """Milliseconds by retrieval stage, live-context lookup, synthesis and validation."""
    stages = {}
    for event in state.get("retrieval_route") or []:
        if isinstance(event.get("elapsed_ms"), (int, float)):
            stages[event["stage"]] = stages.get(event["stage"], 0) + event["elapsed_ms"]
    related = (state.get("related_tickets") or {}).get("elapsed_ms")
    found = (state.get("procedure") or {}).get("latency_ms") or {}
    return {"retrieval": stages, "related_lookup": related,
            "synthesis": found.get("synthesis"), "validation": found.get("validation"),
            "synthesis_cache": found.get("cache")}


def _context_summary(state: dict) -> dict:
    extracted = state.get("issue", {}).get("ticket_context") or {}
    values = extracted.get("values", {})
    return {"known_facts": {key: value for key, value in values.items() if value},
            "identifiers": extracted.get("identifiers", {}),
            "related_open_tickets": state.get("related_tickets", {}),
            "unknown_fields": extracted.get("unknown_fields", []), "conflicts": extracted.get("conflicts", []),
            "origins": extracted.get("origins", {}),
            "next_checks": [f"Confirm {name.replace('_', ' ')} from the current ticket or a read-only system lookup"
                            for name in extracted.get("unknown_fields", []) if name != "release"]}


def investigate(issue_key: str, actor: str, publish: bool = False,
                local_only: bool = False, *, recheck_publish_settings: bool = False) -> dict:
    item_id = uuid.uuid4().hex
    settings = storage.settings()
    state: InvestigationState = {
        "id": item_id, "issue_key": issue_key, "actor": actor,
        "publish_requested": publish, "local_only": local_only,
        "recheck_publish_settings": recheck_publish_settings,
        "settings": settings,
    }
    token = prompt_log.start()
    try:
        result = GRAPH.invoke(state, config={"recursion_limit": 40})
        llm_calls = prompt_log.collected()
    finally:
        prompt_log.reset(token)
    return {
        "investigation_id": item_id,
        "issue_key": result["issue_key"],
        "tier": result["tier"], "reasons": result["reasons"],
        "status": result["status"], "comment_id": result.get("comment_id", ""),
        "comment_body": result["comment_body"],
        "sources": [c.get("key") or c.get("filename") for c in result.get("candidates") or []],
        "source_keys": ([f"RULE:{result['rule'].get('id', '')}"] if result.get("rule") else
                        [c.get("key") or c.get("filename") for c in result.get("candidates") or []]),
        "rerank": result.get("rerank", []),
        "trace_id": result.get("trace_id"),
        "reranker_trace_id": result.get("rerank_trace_id"),
        "specialists": result.get("selected_systems", []),
        "specialist_findings": result.get("specialist_findings", {}),
        "supervisor_summary": result.get("supervisor_summary", ""),
        "branch_drafts": result.get("branch_drafts", {}),
        "branch_agreement": result.get("branch_agreement", ""),
        "supervisor_result": result.get("supervisor_result", {}),
        "retrieval_route": result.get("retrieval_route", []),
        "review_required": result.get("review_required", result["tier"] == "low"),
        "source_details": _source_details(result),
        "draft": result.get("draft", {}),
        "issue_updated": result.get("issue", {}).get("updated", ""),
        "issue_context_hash": hashlib.sha256(result.get("issue", {}).get("query_text", "").encode()).hexdigest(),
        "context_summary": _context_summary(result),
        "related_open_tickets": result.get("related_tickets", {}),
        # Similarity, evidence strength, applicability, validation and review, kept separate.
        "assessment": result.get("assessment", {}),
        # The structured suggested procedure that the comment and dashboard render.
        "procedure": result.get("procedure", {}),
        "latency_ms": _latency(result),
        "llm_calls": llm_calls,
    }

