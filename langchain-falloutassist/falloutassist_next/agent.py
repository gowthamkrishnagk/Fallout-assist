"""LangChain Jira specialist: draft only from selected historical evidence."""

from __future__ import annotations

from typing import Optional

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from pydantic import BaseModel, Field

from .redact import scrub
from .quality import doc_procedure
from .config import config_value
from .execution import deadline_context, remaining
from .tracing import callback_handler
from . import prompt_log
PROMPT_VERSION = "jira-draft-v5-sop-context"
CONTEXT_FIELDS = (("account_type", "customer segment"), ("billing_type", "billing type"),
                  ("order_type", "order type"), ("order_reason", "order reason"),
                  ("step", "failed step"), ("error", "error"),
                  ("target_system", "target system"), ("release", "release"))


class DraftSupport(BaseModel):
    source_key: str = Field(description="Exact additional supporting source key")
    source_excerpt: str = Field(description="Exact excerpt supporting this same action")


class DraftStep(BaseModel):
    text: str = Field(description="A specific proposed action grounded in the source")
    source_key: str = Field(description="Exact source key from the supplied candidates")
    source_excerpt: str = Field(description="An exact excerpt from that source supporting the action")
    supporting_sources: list[DraftSupport] = Field(default_factory=list)


class DraftResponse(BaseModel):
    # Defaults keep a draft whose model omitted these fields; a draft without steps is
    # still treated as declined by every gate.
    decline: bool = Field(default=False, description="True if the evidence does not support a usable fix")
    reason: str = Field(default="", description="Short explanation of the evidence decision")
    steps: list[DraftStep] = Field(default_factory=list)
    explanation: list[str] = Field(
        default_factory=list, max_length=4,
        description="Up to 4 short bullets explaining why the cited fix fits this ticket: compare "
                    "the current ticket's failed step, error and order context with the cited source, "
                    "and name any difference the engineer must check")


def ticket_context_lines(ticket_context: dict | None) -> str:
    values = (ticket_context or {}).get("values") or {}
    lines = [f"- {label}: {_scrub(str(values[name]))[:300]}"
             for name, label in CONTEXT_FIELDS if values.get(name)]
    unknown = [label for name, label in CONTEXT_FIELDS
               if name in (ticket_context or {}).get("unknown_fields", [])]
    if unknown:
        lines.append("- not stated in the ticket: " + ", ".join(unknown))
    related = (ticket_context or {}).get("related_open_tickets") or {}
    for ticket in related.get("tickets") or []:
        lines.append(f"- Related open ticket {ticket['key']}: status={ticket['status']}; shares "
                     + ", ".join(ticket.get("matched_on") or []))
    if related.get("tickets"):
        lines.append("- Shared references are live context only. They do not establish a common root cause, a blocking dependency or a verified workaround.")
    return "\n".join(lines) or "- no structured fields extracted"


def _scrub(text: str) -> str:
    return scrub(text)


def chat_model(temperature: float, timeout: float | None = None):
    provider = config_value("CHAT_PROVIDER")
    if provider == "azure_responses":
        from urllib.parse import urlsplit
        endpoint = config_value("AZURE_RESPONSES_ENDPOINT").strip().rstrip('/')
        key = config_value("AZURE_RESPONSES_API_KEY")
        deployment = config_value("AZURE_RESPONSES_DEPLOYMENT")
        effort = config_value("AZURE_RESPONSES_REASONING_EFFORT")
        parsed = urlsplit(endpoint)
        if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
                or parsed.path or parsed.query or parsed.fragment):
            raise RuntimeError("Azure Responses endpoint must be an HTTPS resource origin")
        if not key or ',' in key or not deployment:
            raise RuntimeError("Azure Responses endpoint, deployment and one API key are required")
        if effort not in {"none", "low", "medium", "high", "xhigh", "max"}:
            raise RuntimeError("Invalid Azure Responses reasoning effort")
        options = dict(model=deployment, base_url=endpoint + '/openai/v1/', api_key=key,
                       use_responses_api=True, reasoning={'effort': effort}, store=False,
                       http_socket_options=(),
                       max_retries=0 if deadline_context.get() is not None else 1,
                       timeout=min(remaining(45), timeout) if timeout else remaining(45))
        if effort == 'none':
            options['temperature'] = temperature
        return ChatOpenAI(**options)
    if provider == "openai":
        key = config_value("OPENAI_API_KEY")
        model = config_value("OPENAI_CHAT_MODEL")
        effort = config_value("OPENAI_CHAT_REASONING_EFFORT")
        if not key or "," in key:
            raise RuntimeError("Configure one OpenAI API key for this project")
        if model != "gpt-6.1-terra" or effort not in {"none", "low", "medium", "high", "xhigh", "max"}:
            raise RuntimeError("Invalid OpenAI chat model or reasoning effort")
        options = dict(model=model, api_key=key, use_responses_api=True,
                       reasoning={"effort": effort}, store=False,
                       max_retries=0 if deadline_context.get() is not None else 1,
                       timeout=min(remaining(45), timeout) if timeout else remaining(45))
        if effort == "none":
            options["temperature"] = temperature
        return ChatOpenAI(**options)
    if provider != "azure":
        raise RuntimeError("Invalid chat provider")
    endpoint = config_value("AZURE_OPENAI_ENDPOINT")
    key = config_value("AZURE_OPENAI_API_KEY")
    deployment = config_value("AZURE_OPENAI_CHAT_DEPLOYMENT")
    version = config_value("AZURE_OPENAI_API_VERSION")
    if not all((endpoint, key, deployment, version)):
        raise RuntimeError("Azure OpenAI chat configuration is incomplete")
    if "," in key:
        raise RuntimeError("Configure one Azure OpenAI API key for this project")
    return AzureChatOpenAI(
        azure_endpoint=endpoint, api_key=key, azure_deployment=deployment,
        api_version=version, temperature=temperature,
        max_retries=0 if deadline_context.get() is not None else 1,
        timeout=min(remaining(45), timeout) if timeout else remaining(45),
    )


class ExplanationResponse(BaseModel):
    explanation: list[str] = Field(default_factory=list, max_length=4)


def explain_fix(query_text: str, ticket_context: dict | None, draft: dict,
                candidates: list[dict], temperature: float, timeout: float) -> list[str]:
    """Explain an already validated fix. The steps are context only and are never rewritten."""
    cited = {citation.get("source_key", "") for step in draft.get("steps") or []
             for citation in [step, *(step.get("supporting_sources") or [])]}
    sources = [c for c in candidates if (c.get("key") or c.get("filename") or "") in cited][:3]
    if not sources:
        return []
    described = "\n".join(
        f"- {c.get('key') or c.get('filename')} [{'SOP' if c.get('type') == 'doc' else 'past Jira ticket'}]: "
        f"failed step={_scrub(c.get('step', ''))[:120]}; "
        f"error={_scrub(c.get('error', ''))[:240]}; order type={_scrub(c.get('order_type', ''))[:80]}; "
        f"order reason={_scrub(c.get('order_reason', ''))[:100]}; "
        f"resolved={str(c.get('resolution_at') or 'unknown')[:10]}; "
        f"resolution={_scrub(c.get('comment', ''))[:1200]}" for c in sources)
    steps = "\n".join(f"{index}. {_scrub(step.get('text', ''))[:400]} (source {step.get('source_key', '')})"
                      for index, step in enumerate(draft.get("steps") or [], 1))
    prompt = (
        "An engineer will read this suggested workaround for a Jira order fallout. Write 3 or 4 "
        "bullets, one fact each, at most 160 characters, plain words: (1) what matches between this "
        "ticket and the cited past ticket (failed step, error, order type or reason, system); (2) what "
        "the fix does about the failure; (3) the difference or missing detail to check before acting. "
        "Use only facts visible below, mention the past ticket key once in the first bullet, do not "
        "append source notes in brackets, do not add new actions, do not guess causes the sources "
        "don't state, and never say the fix is verified or guaranteed.\n\n"
        f"Current ticket context:\n{ticket_context_lines(ticket_context)}\n\n"
        f"Current failure:\n{_bounded_query(_scrub(query_text), 1200)}\n\n"
        f"Suggested fix:\n{steps}\n\nCited sources:\n{described}"
    )
    model = chat_model(temperature, timeout).with_structured_output(ExplanationResponse)
    return list(model.invoke(prompt).explanation)


def draft_fix(query_text: str, candidates: list[dict], temperature: float,
              use_langfuse: bool, ticket_context: dict | None = None) -> tuple[dict, Optional[str]]:
    """Run the Jira specialist. Tool access is limited to the selected sources."""
    if not candidates:
        return {"decline": True, "reason": "No candidates", "steps": []}, None
    allowed = {(c.get("key") or c.get("filename") or ""): c for c in candidates}

    @tool
    def read_historical_resolution(source_key: str) -> str:
        """Read a selected historical Jira resolution or approved document by exact source key."""
        candidate = allowed.get(source_key)
        if candidate is None:
            return "Source key is not in the selected candidate list."
        return _scrub(candidate.get("comment", ""))[:2000]

    descriptions = []
    for c in candidates:
        key = c.get("key") or c.get("filename") or ""
        if c.get("type") == "doc":
            descriptions.append(
                f"- {key} [SOP: {_scrub(c.get('summary', ''))[:160]}]: "
                f"failed step={_scrub(c.get('step', ''))[:120]}; error={_scrub(c.get('error', ''))[:240]}; "
                f"order reason={_scrub(c.get('order_reason', ''))[:100]}; "
                f"order type={_scrub(c.get('order_type', ''))[:80]}; "
                f"procedure={_scrub(doc_procedure(c.get('comment', ''), c.get('step', '')))[:2000]}")
            continue
        descriptions.append(
            f"- {key} [past Jira ticket]: summary={_scrub(c.get('summary', ''))[:160]}; "
            f"failed step={_scrub(c.get('step', ''))[:120]}; "
            f"error={_scrub(c.get('error', ''))[:240]}; "
            f"order reason={_scrub(c.get('order_reason', ''))[:100]}; "
            f"order type={_scrub(c.get('order_type', ''))[:80]}; "
            f"release={_scrub(c.get('release', ''))[:50]}; "
            f"resolved={str(c.get('resolution_at') or 'unknown')[:10]}; "
            f"workaround version={(c.get('workaround_version') or {}).get('version_number', 'unversioned')}; "
            f"raw match score={float(c.get('score') or 0):.3f}; "
            f"resolution={_scrub(c.get('comment', ''))[:1500]}"
        )
    prompt = (
        "Investigate this Jira order fallout using only the selected historical sources. "
        "Read a source with the tool if you need more context. Return a structured draft. "
        "Every action must name one source key and quote an exact supporting excerpt "
        "from that source. Do not invent record IDs, field values, API operations, or "
        "steps. If no source gives a clear applicable action, decline. "
        "Preserve the source's action clauses, objects, values, negation and conditions; "
        "change only tense or articles. Do not omit preconditions or reorder dependent actions. "
        "A similar failure is a lead, not proof that the fix applies to this customer.\n"
        "Sources marked SOP are the team's standard operating procedures; sources marked past Jira "
        "ticket are how engineers actually resolved the same failure. Use them together: when an SOP "
        "covers this failed step and error, follow its procedure and cite it, and use matching Jira "
        "resolutions to confirm or add the specific action. If the SOP and the Jira resolutions "
        "disagree, keep to the SOP and say so in the explanation. Copy SOP action lines as written: "
        "keep every line of the SOP procedure in order, group consecutive lines into one step "
        "separated by '; ' to stay within 5 steps, and quote those lines as the excerpt. Add a "
        "Jira action only when the SOP does not already cover it: as its own step, in that "
        "ticket's own words with nothing added, citing that ticket. When Jira tickets repeat an "
        "SOP action, name them in the explanation as confirming the SOP; do not attach them as "
        "supporting sources of the SOP step. When explaining an SOP, give the order types and "
        "reasons it lists exactly as shown; if this ticket's differ, say that it must be checked. Never add a "
        "check, confirmation or verification step that no source states.\n"
        "In explanation, give up to 4 short bullets for the engineer, one fact each, at most 160 "
        "characters: why the cited source matches this ticket (same failed step, same error, same "
        "order type or reason, same system), what the fix does about the failure, and any "
        "difference between this ticket and the source that must be checked first. State only "
        "facts visible in the ticket context or the sources, name the source key once, do not "
        "append source notes in brackets, and never say the fix is verified or guaranteed. "
        "If you decline, explain what is missing.\n\n"
        f"Current ticket context:\n{ticket_context_lines(ticket_context)}\n\n"
        f"Current failure:\n{_bounded_query(_scrub(query_text))}\n\n"
        "Selected sources:\n" + "\n".join(descriptions)
    )
    system_prompt = (
        "You are the Jira historical-resolution specialist for FalloutAssist. "
        "Use only supplied evidence. Return concise, actionable steps with exact "
        "source excerpts. Never claim that a historical match is a verified fix "
        "for the current ticket."
    )
    agent = create_agent(
        model=chat_model(temperature),
        tools=[read_historical_resolution],
        response_format=DraftResponse,
        system_prompt=system_prompt,
    )
    callbacks = []
    handler = None
    if use_langfuse:
        try:
            handler = callback_handler()
            callbacks.append(handler)
        except Exception:
            handler = None  # Tracing is optional; the application audit is not.
    config = {"callbacks": callbacks, "recursion_limit": 8, "metadata": {"prompt_version": PROMPT_VERSION}}
    with prompt_log.record("draft", PROMPT_VERSION, system_prompt, prompt) as call:
        config["callbacks"] = [*callbacks, call["_recorder"]]
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": prompt}]}, config=config)
        except Exception as exc:
            # The model occasionally returns malformed structured output; one retry recovers it.
            if "StructuredOutput" not in type(exc).__name__:
                raise
            result = agent.invoke({"messages": [{"role": "user", "content": prompt}]}, config=config)
        call["trace_id"] = getattr(handler, "last_trace_id", None) if handler else None
    structured = result.get("structured_response")
    if isinstance(structured, DraftResponse):
        draft = structured.model_dump()
    elif isinstance(structured, dict):
        draft = DraftResponse.model_validate(structured).model_dump()
    else:
        raise RuntimeError("Jira specialist returned no structured draft")
    trace_id = getattr(handler, "last_trace_id", None) if handler else None
    return draft, trace_id


def _bounded_query(value: str, limit: int = 1800) -> str:
    if len(value) <= limit:
        return value
    head = limit // 2
    return value[:head] + "\n...[middle omitted]...\n" + value[-(limit - head):]

