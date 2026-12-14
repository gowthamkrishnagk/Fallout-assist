"""In-app run tracing: a LangChain callback that records every step of a model call.

Each step (agent graph node, model call, tool call) becomes a span with its parent,
start offset, duration, status, token usage and short input/output previews. The
spans are saved with the investigation (or returned with a chat answer) so the UI
can draw the full trace without an external tracing service.
"""

from __future__ import annotations

import json
import threading
from time import monotonic
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from .redact import scrub

MAX_SPANS, PREVIEW = 80, 1200


def _preview(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        try:
            value = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            value = str(value)
    value = scrub(value)
    return value if len(value) <= PREVIEW else value[:PREVIEW] + f"… [{len(value) - PREVIEW} more characters]"


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):  # multi-part content
        content = " ".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
    return str(content or "")


def _usage(response: Any) -> dict:
    """Token usage from either the provider's llm_output or the message's usage_metadata."""
    usage = {}
    token_usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
    if token_usage:
        usage = {"input": token_usage.get("prompt_tokens"), "output": token_usage.get("completion_tokens"),
                 "total": token_usage.get("total_tokens")}
    else:
        for generations in getattr(response, "generations", None) or []:
            for generation in generations:
                meta = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                if meta:
                    usage = {"input": meta.get("input_tokens"), "output": meta.get("output_tokens"),
                             "total": meta.get("total_tokens")}
    return {key: int(value) for key, value in usage.items() if isinstance(value, (int, float))}


class TraceRecorder(BaseCallbackHandler):
    """Collects spans for one model call or chat turn. Safe to use from several threads."""

    raise_error = False  # tracing must never break the run

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = monotonic()
        self._spans: dict[str, dict] = {}
        self._order: list[str] = []
        self.dropped = 0

    # -- span bookkeeping --------------------------------------------------
    def _open(self, run_id, parent_run_id, kind: str, name: str, **fields) -> None:
        with self._lock:
            key = str(run_id)
            if key in self._spans:  # LangGraph can report the same run's start twice: keep the first
                return
            if len(self._order) >= MAX_SPANS:
                self.dropped += 1
                return
            self._spans[key] = {"id": key, "parent": str(parent_run_id) if parent_run_id else None,
                                "kind": kind, "name": name or kind, "status": "running",
                                "start_ms": round((monotonic() - self._started) * 1000),
                                "elapsed_ms": None, **fields}
            self._order.append(key)

    def _close(self, run_id, status: str, **fields) -> None:
        with self._lock:
            span = self._spans.get(str(run_id))
            if span is None:
                return
            span.update(status=status, elapsed_ms=round((monotonic() - self._started) * 1000) - span["start_ms"],
                        **fields)

    # -- LangChain callbacks -----------------------------------------------
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        self._open(run_id, parent_run_id, "step", name)

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._close(run_id, "ok")

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._close(run_id, "error", error=type(error).__name__)

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, metadata=None, **kwargs):
        meta = metadata or {}
        model = meta.get("ls_model_name") or (serialized or {}).get("kwargs", {}).get("azure_deployment") or ""
        last = messages[-1][-1] if messages and messages[-1] else None
        self._open(run_id, parent_run_id, "model", kwargs.get("name") or (serialized or {}).get("name") or "chat model",
                   model=str(model), messages=sum(len(batch) for batch in messages),
                   input=_preview(_message_text(last)) if last is not None else "")

    def on_llm_start(self, serialized, prompts, *, run_id, parent_run_id=None, **kwargs):
        self._open(run_id, parent_run_id, "model", (serialized or {}).get("name") or "model",
                   input=_preview(prompts[-1] if prompts else ""))

    def on_llm_end(self, response, *, run_id, **kwargs):
        output, tool_calls = "", []
        for generations in getattr(response, "generations", None) or []:
            for generation in generations:
                message = getattr(generation, "message", None)
                output = _message_text(message) if message is not None else getattr(generation, "text", "")
                tool_calls = [call.get("name") for call in (getattr(message, "tool_calls", None) or [])]
        self._close(run_id, "ok", tokens=_usage(response), output=_preview(output),
                    tool_calls=[name for name in tool_calls if name])

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._close(run_id, "error", error=type(error).__name__)

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, inputs=None, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        self._open(run_id, parent_run_id, "tool", name, input=_preview(inputs if inputs is not None else input_str))

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._close(run_id, "ok", output=_preview(getattr(output, "content", output)))

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._close(run_id, "error", error=type(error).__name__)

    # -- results -----------------------------------------------------------
    def spans(self) -> list[dict]:
        """Spans in start order, timed from the first recorded step (so the waterfall starts at 0)."""
        with self._lock:
            spans = [dict(self._spans[key]) for key in self._order]
        base = min((span["start_ms"] for span in spans), default=0)
        for span in spans:
            span["start_ms"] -= base
        return spans

    def totals(self) -> dict:
        spans = self.spans()
        models = [span for span in spans if span["kind"] == "model"]
        tokens = {"input": 0, "output": 0, "total": 0}
        for span in models:
            for key in tokens:
                tokens[key] += int((span.get("tokens") or {}).get(key) or 0)
        return {"model_calls": len(models), "tool_calls": sum(span["kind"] == "tool" for span in spans),
                "tokens": tokens, "tokens_reported": any(span.get("tokens") for span in models),
                "spans_dropped": self.dropped}
