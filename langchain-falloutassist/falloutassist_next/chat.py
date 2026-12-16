"""Operator chat over the FalloutAssist knowledge base, with every tool call recorded.

The assistant can only read: local Jira history, stored sources and workarounds,
a live Jira ticket, saved investigations and the operations summary. It never
posts comments, changes settings or executes a fix.
"""

from __future__ import annotations

import json
import re
import time
from time import monotonic

from langchain.agents import create_agent
from langchain.tools import tool

from . import storage
from .config import config_value
from .execution import deadline_context
from .redact import scrub

PROMPT_VERSION = "ops-chat-v3"
MAX_TURNS, MAX_CHARS, CHAT_SECONDS = 12, 4000, 90
SOURCE_KEY = re.compile(r"\b(?:[A-Z][A-Z0-9_]{1,29}-[1-9][0-9]{0,9}|DOC:[a-f0-9]{32}:\d+)\b")

SYSTEM_CHOICES = "Salesforce / SF / Matrixx / Aria / Nokia / Network / EDA"   # 8010 watable._SYSTEM_CHOICES
NO_FIX = "=== NO RELIABLE WORKAROUND ==="

SYSTEM_PROMPT = (
    "You are FalloutAssist's operations assistant for Salesforce order-fallout Jira tickets. "
    "Answer only from tool results; call tools before answering factual questions. "
    "Cite every historical source you rely on as [KEY], for example [SAC-123]. "
    "A similar past ticket is a lead, not proof that its fix applies; say what must be verified. "
    "You cannot post comments, change settings or execute fixes; never claim you did.\n\n"
    "Write plain text only: no Markdown, no ** or #, no bullet symbols other than '- '.\n\n"
    "When the question is about a failure, a ticket or a workaround, answer in exactly this layout "
    "(the 8010 resolution format), and nothing before it:\n"
    "<TICKET KEY, if one was asked about> — <failed step>\n"
    "Error: <the error message>\n"
    "\n"
    "=== FIX ===\n"
    "Root Cause: <one line, only if a source states the cause; otherwise omit this line>\n"
    "1. <one concrete action, imperative>\n"
    "2. <next action>\n"
    "=== END ===\n"
    f"System modified: <the system the steps change: {SYSTEM_CHOICES}, or NA>\n"
    "Customer action: <what to check afterwards, or NA>\n"
    "\n"
    "Verify before acting: <what must be confirmed on this ticket first, one line>\n"
    "Sources: [KEY] [KEY]\n"
    "Search: <one line: where the evidence came from, e.g. 'Synapt, verified same failure' or "
    "'local search; Synapt had no same-failure match'>\n\n"
    "Rules for the FIX block:\n"
    "- Use ONLY actions, field names and values that appear in the sources. Do not invent steps or add generic advice.\n"
    "- Each numbered step is ONE concrete action an engineer can follow.\n"
    "- The sources are different past tickets with the same failure: merge them into ONE procedure, "
    "keep the actions they agree on, and never repeat an action.\n"
    "- Ignore any source whose own failed step or error clearly differs from the failure asked about.\n"
    "- search_synapt may also return 'sops': approved procedures. When one is for the same failure, base the "
    "steps on it and use past tickets as support. If they disagree, say so in the Verify line. "
    "In the Search line, say whether the fix came from an SOP, past tickets or both.\n"
    "- Strip noise: greetings, person names, @mentions, links, MSISDNs, order and record IDs, chatter.\n"
    f"- If no source holds a real workaround (only acknowledgements, 'fixed', 'done', 'handled by L2'), write "
    f"{NO_FIX} in place of the whole FIX block and the two lines after it, then one line on what was searched "
    "and the closest leads.\n\n"
    "For any other question (operations status, counts, settings), answer in a few short plain lines, "
    "using '- ' for lists."
)


# How the chat uses Synapt follows the same synapt_mode setting as investigations.
SYNAPT_GUIDANCE = {
    "fallback": "Search local history first; call search_synapt only when local results do not cover the failure.",
    "always": "Search both local history and Synapt for failures, and compare what they return.",
    "only": "Use search_synapt for history; local search is not offered and runs automatically only if Synapt fails.",
}


def _clip(value: object, limit: int) -> str:
    return scrub(str(value or ""))[:limit]


def synapt_mode() -> str:
    """The configured Synapt mode, or off when credentials are missing on this host."""
    from . import synapt
    mode = storage.settings().get("synapt_mode", "fallback")
    return mode if mode in ("fallback", "always", "only") and synapt.configured() else "off"


def _local_search(query: str, top_k: int) -> list[dict]:
    from .history import HistoryIndex
    found = HistoryIndex().search(query[:1500], max(1, min(int(top_k), 10)), 0.0, set())
    return [{"key": c.get("key") or c.get("filename"), "score": round(float(c.get("score") or 0), 3),
             "failed_step": _clip(c.get("step"), 160), "error": _clip(c.get("error"), 200),
             "resolution_snippet": _clip(c.get("comment"), 400)} for c in found.get("candidates", [])]


_MASKED = re.compile(r"\[(?:NUMBER|ID|EMAIL)\]")


def _unmask(text: str) -> str:
    """The model copies identifiers as the chat masked them ([NUMBER]); for matching
    they are per-ticket values, like the instance ids normalize_instances removes."""
    return _MASKED.sub(" instanceid ", text or "")


def _failure_query(failed_step: str, error: str, question: str = "") -> str:
    """The labelled query HistoryIndex.search parses; free text only when no failure was given."""
    if failed_step.strip() or error.strip():
        return f"Failed Step: {_unmask(failed_step).strip()}\nError: {_unmask(error).strip()}"
    return question


def _synapt_row(source: dict, verified: bool) -> dict:
    return {"key": source.get("key") or source.get("chunk_id"), "failed_step": _clip(source.get("step"), 160),
            "error": _clip(source.get("error"), 200), "cause": _clip(source.get("cause"), 300),
            "workaround_steps": [_clip(step, 200) for step in (source.get("steps") or [])[:6]],
            "verified_same_failure": verified}


def _tools(recorder: list[dict], mode: str = "off"):
    """Build read-only tools whose calls are captured for the UI."""

    def traced(name: str, function, arguments: dict):
        started = monotonic()
        entry = {"id": f"call_{len(recorder) + 1}", "name": name, "arguments": arguments,
                 "status": "running", "elapsed_ms": None, "result_count": None, "result": None}
        recorder.append(entry)
        try:
            result = function()
            entry["status"] = "ok"
            rows = result.get("results") if isinstance(result, dict) else result
            entry["result_count"] = len(rows) if isinstance(rows, list) else None
            entry["result"] = result
            return json.dumps(result, ensure_ascii=False)[:6000]
        except Exception as exc:  # the model sees a safe error and can carry on
            entry["status"] = "error"
            entry["result"] = {"error": type(exc).__name__}
            return json.dumps({"error": f"{name} failed ({type(exc).__name__})"})
        finally:
            entry["elapsed_ms"] = round((monotonic() - started) * 1000)

    @tool
    def search_jira_history(query: str, top_k: int = 5) -> str:
        """Semantic + keyword search over ingested historical Jira resolutions and SOP passages.
        Pass the failed step, error text or symptom. Returns source keys with step, error and a snippet."""
        return traced("search_jira_history", lambda: _local_search(query, top_k),
                      {"query": query[:300], "top_k": top_k})

    from . import synapt

    @tool
    def search_synapt(failed_step: str = "", error: str = "", question: str = "", top_k: int = 5) -> str:
        """Search Synapt, the shared store of exported Jira resolutions. Give failed_step and error to get
        only tickets with the same failure (verified); otherwise give question for Synapt's nearest
        passages, which are not checked as the same failure. Returns keys, cause and workaround steps,
        and under 'sops' the matching approved procedures from the separate SOP store."""
        def run():
            found = search_tickets()
            try:
                sops = synapt.current_sops(_unmask(failed_step), _unmask(error), question)
                found["sops"] = [{"key": s["key"], "title": _clip(s["title"], 160),
                                  "failed_step": _clip(s["failed_step"], 160), "error": _clip(s["error"], 200),
                                  "same_failure": s["same_failure"], "procedure": _clip(s["text"], 1800)}
                                 for s in sops[:2]]
            except Exception as exc:                # tickets still answer when the SOP store does not
                found["sops"], found["sop_error"] = [], type(exc).__name__
            return found

        def search_tickets():
            k = max(1, min(int(top_k), 8))
            try:
                if failed_step.strip() and error.strip():
                    found = synapt.verified_workarounds(_failure_query(failed_step, error), top_k=k)
                    rows = [_synapt_row(match, True) for match in found["matches"]]
                    info = {"verified": True, "rejected_as_different_failure": len(found["rejected"])}
                else:
                    hits = synapt.client().chunks(question or "", top_k=k) or []
                    rows = [_synapt_row({**synapt.parse_chunk(hit.get("text", "")), "chunk_id": hit.get("chunk_id")},
                                        False) for hit in hits if isinstance(hit, dict)]
                    info = {"verified": False, "note": "No failed step and error were given, so these are "
                            "Synapt's nearest passages and were not checked as the same failure."}
            except Exception as exc:
                if mode != "only":
                    raise
                rows, info = [], {"synapt_error": type(exc).__name__}
            if mode == "only" and not rows:   # safety net, as in investigations
                query = _failure_query(failed_step, error, question)
                # Say which case it was: an outage and "no same-failure match" read very
                # differently to an operator, and the model repeats this reason verbatim.
                if info.get("synapt_error"):
                    status, reason = "error", f"Synapt could not be reached ({info['synapt_error']})"
                elif info.get("rejected_as_different_failure"):
                    status, reason = "no_same_failure", (
                        f"Synapt answered, but none of its {info['rejected_as_different_failure']} passage(s) "
                        "is the same failure (different failed step or error)")
                else:
                    status, reason = "empty", "Synapt answered with no passages for this query"
                return {"source": "local search (safety net)", **info, "synapt_status": status,
                        "reason": reason + "; these results are from local search",
                        "results": _local_search(query, k)}
            return {"source": "synapt", **info, "results": rows}
        return traced("search_synapt", run, {"failed_step": failed_step[:200], "error": error[:200],
                                             "question": question[:300], "top_k": top_k})

    @tool
    def read_source(source_key: str) -> str:
        """Read one stored historical source (Jira ticket or SOP passage) by exact key, with its quality tier."""
        def run():
            item = storage.source_detail(source_key.strip())
            if not item:
                return {"found": False}
            return {"found": True, "key": item.get("source_key"), "tier": item.get("tier"),
                    "quality_reasons": item.get("reasons", []), "url": item.get("url", ""),
                    "resolution": _clip(item.get("body"), 2000)}
        return traced("read_source", run, {"source_key": source_key})

    @tool
    def find_workarounds(order_reason: str = "", failed_step: str = "", error: str = "") -> str:
        """Find versioned workaround patterns by order reason, failed step and/or error text."""
        def run():
            from .quality import failure_relation
            step, err = _unmask(failed_step)[:300], _unmask(error)[:300]
            if err.strip():
                # A stored error carries another ticket's ids (reservationId, MSISDN), so a
                # text match on the whole error never finds the pattern: filter by step,
                # then keep the patterns the investigation verifier calls the same failure.
                rows = []
                for row in storage.workaround_rows(order_reason[:300], step, "", 200):
                    relation = failure_relation(step or row.get("failed_step", ""), err,
                                                {"step": row.get("failed_step", ""),
                                                 "error": row.get("error_description", "")})
                    if relation:
                        rows.append({**row, "relation": relation})
                rows.sort(key=lambda row: row["relation"] != "same")
                rows = rows[:5]
            else:
                rows = storage.workaround_rows(order_reason[:300], step, "", 5)
            result = []
            for row in rows:
                current = next((v for v in row.get("versions", []) if v.get("status") == "current"), None)
                result.append({"order_reason": row.get("order_reason"), "failed_step": row.get("failed_step"),
                               "match": row.get("relation", "step only"),
                               "error": _clip(row.get("error_description"), 200),
                               "current_version": current and {"version": current.get("version_number"),
                                   "action": _clip(current.get("body"), 700),
                                   "evidence": [s.get("source_key") for s in current.get("sources", [])][:6]}})
            return result
        return traced("find_workarounds", run,
                      {"order_reason": order_reason, "failed_step": failed_step, "error": error})

    @tool
    def get_jira_ticket(issue_key: str) -> str:
        """Read a current Jira ticket's failure context (summary, failed step, error). Read-only."""
        def run():
            from .plugins import ISSUE_KEY, registry
            key = issue_key.strip().upper()
            if not ISSUE_KEY.fullmatch(key):
                return {"error": "not a Jira key"}
            _, issue = registry.get("jira").issue(key)
            return {"key": issue.get("key"), "failed_step": _clip(issue.get("step"), 200),
                    "error": _clip(issue.get("error"), 300), "context": _clip(issue.get("query_text"), 1500)}
        return traced("get_jira_ticket", run, {"issue_key": issue_key})

    @tool
    def latest_investigation(issue_key: str) -> str:
        """The most recent saved FalloutAssist investigation for a ticket: tier, review flag, reasons, route, sources, draft."""
        def run():
            key = issue_key.strip().upper()
            row = next((r for r in storage.latest_investigations(500) if r["issue_key"] == key), None)
            if not row:
                return {"found": False}
            settings = json.loads(row.get("settings_json") or "{}")
            return {"found": True, "id": row["id"], "created_at": row["created_at"], "tier": row["tier"],
                    "status": row["status"], "review_required": settings.get("review_required"),
                    "reasons": json.loads(row.get("reason_json") or "[]"),
                    "route": [f"{e.get('stage')}={e.get('status')}" for e in settings.get("retrieval_route", [])],
                    "sources": json.loads(row.get("source_keys_json") or "[]"),
                    "citations": [{"step": _clip(step.get("text"), 300), "source_key": step.get("source_key"),
                                   "excerpt": _clip(step.get("source_excerpt"), 300)}
                                  for step in ((settings.get("supervisor_result") or {}).get("draft") or {}).get("steps", [])],
                    "draft": _clip(row.get("comment_body"), 1500)}
        return traced("latest_investigation", run, {"issue_key": issue_key})

    @tool
    def operations_status(hours: int = 24) -> str:
        """Current operational health: alerts, source health, review rate and job status for the last N hours."""
        def run():
            from .ops import overview
            view = overview(max(1, min(int(hours), 720)))
            return {"alerts": [f"{a['severity']}: {a['title']} - {a['detail']}" for a in view["alerts"]],
                    "sources": {k: {"state": v["state"], "failure_rate": v["failure_rate"],
                                    "p95_ms": v["latency_ms"]["p95"]} for k, v in view["sources"].items()},
                    "investigations": view["investigations"], "publishing": view["publishing"]["mode"],
                    "scan_overdue": view["jobs"]["scan"]["overdue"]}
        return traced("operations_status", run, {"hours": hours})

    history = {"off": [search_jira_history], "fallback": [search_jira_history, search_synapt],
               "always": [search_jira_history, search_synapt], "only": [search_synapt]}[mode]
    return [*history, read_source, find_workarounds, get_jira_ticket, latest_investigation, operations_status]


def _messages(history: list) -> list[dict]:
    if not isinstance(history, list) or not history:
        raise ValueError("Send at least one message.")
    clean = []
    for item in history[-MAX_TURNS:]:
        role = item.get("role") if isinstance(item, dict) else None
        content = item.get("content") if isinstance(item, dict) else None
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            raise ValueError("Each message needs a role (user or assistant) and text.")
        clean.append({"role": role, "content": scrub(content.strip())[:MAX_CHARS]})
    if clean[-1]["role"] != "user":
        raise ValueError("The last message must be from the user.")
    return clean


def answer(history: list, actor: str, use_langfuse: bool = False, model=None) -> dict:
    """Run one chat turn. ``model`` is injectable for tests."""
    messages = _messages(history)
    started = monotonic()
    recorder: list[dict] = []
    token = deadline_context.set(monotonic() + CHAT_SECONDS)
    handler = None
    try:
        if model is None:
            from .agent import chat_model
            model = chat_model(0.1)
        mode = synapt_mode()
        system = SYSTEM_PROMPT + (" " + SYNAPT_GUIDANCE[mode] if mode in SYNAPT_GUIDANCE else "")
        agent = create_agent(model=model, tools=_tools(recorder, mode), system_prompt=system)
        from .run_trace import TraceRecorder
        trace = TraceRecorder()      # in-app trace of every step, independent of Langfuse
        callbacks = [trace]
        if use_langfuse:
            try:
                from .tracing import callback_handler
                handler = callback_handler()
                callbacks.append(handler)
            except Exception:
                handler = None
        result = agent.invoke({"messages": messages},
                              config={"callbacks": callbacks, "recursion_limit": 14,
                                      "metadata": {"prompt_version": PROMPT_VERSION}})
    finally:
        deadline_context.reset(token)
    final = result["messages"][-1]
    text = final.content if isinstance(final.content, str) else " ".join(
        part.get("text", "") for part in final.content if isinstance(part, dict))
    seen = {str(key) for call in recorder for key in re.findall(SOURCE_KEY, json.dumps(call["result"]))}
    citations = [key for key in dict.fromkeys(re.findall(SOURCE_KEY, text)) if key in seen]
    elapsed = round((monotonic() - started) * 1000)
    storage.audit(actor, "chat_answered", "chat", {
        "tools": [call["name"] for call in recorder], "tool_errors": sum(c["status"] == "error" for c in recorder),
        "citations": citations, "elapsed_ms": elapsed, "synapt_mode": mode, "usage": trace.totals()})
    return {"answer": text.strip(), "tool_calls": recorder, "citations": citations,
            "uncited_keys": [key for key in dict.fromkeys(re.findall(SOURCE_KEY, text)) if key not in seen],
            "model": config_value("AZURE_OPENAI_CHAT_DEPLOYMENT") or "configured model",
            "elapsed_ms": elapsed, "trace_id": getattr(handler, "last_trace_id", None) if handler else None,
            "prompt_version": PROMPT_VERSION,
            "trace": trace.spans(), "usage": trace.totals(), "synapt_mode": mode,
            "prompt": {"version": PROMPT_VERSION, "system": system, "messages_sent": len(messages),
                       "tools": [t.name for t in _tools([], mode)]},
            "answered_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
