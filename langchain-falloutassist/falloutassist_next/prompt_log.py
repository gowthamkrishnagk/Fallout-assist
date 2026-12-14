"""Per-investigation record of every model call: stage, prompt, status and timing.

``investigate`` opens a log, the model call sites record into it, and the saved
investigation keeps it so operators can see exactly what each unattended run
asked the model. Stage threads copy the context, so they share the same list.
Outside an investigation nothing is recorded.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic

from .config import config_value

PROMPT_CHARS = 6000  # bounded so stored investigations stay small
_calls: ContextVar[list | None] = ContextVar("fa_llm_calls", default=None)


def start():
    return _calls.set([])


def reset(token) -> None:
    _calls.reset(token)


def collected() -> list[dict]:
    # Keys starting with "_" hold live objects (the step recorder) and are never saved.
    return [{k: v for k, v in entry.items() if not k.startswith("_")} for entry in (_calls.get() or [])]


def _model_name() -> str:
    try:
        return config_value("AZURE_OPENAI_CHAT_DEPLOYMENT") or ""
    except Exception:  # recording must never break a model call
        return ""


def _clip(text: str) -> str:
    text = str(text or "")
    if len(text) <= PROMPT_CHARS:
        return text
    half = PROMPT_CHARS // 2
    return f"{text[:half]}\n…[{len(text) - PROMPT_CHARS} characters omitted]…\n{text[-half:]}"


def note(stage: str, prompt_version: str, **fields) -> None:
    """A model step that made no call (for example, a match-score cache hit)."""
    log = _calls.get()
    if log is not None:
        log.append({"stage": stage, "prompt_version": prompt_version, "status": "not_called", **fields})


@contextmanager
def record(stage: str, prompt_version: str, system: str, user: str):
    from .run_trace import TraceRecorder
    recorder = TraceRecorder()
    entry = {"stage": stage, "prompt_version": prompt_version,
             "model": _model_name(),
             "system": _clip(system), "user": _clip(user), "status": "running", "elapsed_ms": None,
             "_recorder": recorder}  # pass entry["_recorder"] in the call's callbacks
    log = _calls.get()
    if log is not None:
        log.append(entry)
    started = monotonic()
    try:
        yield entry
        entry["status"] = "ok"
    except Exception as exc:
        entry.update(status="error", error_type=type(exc).__name__)
        raise
    finally:
        entry["elapsed_ms"] = round((monotonic() - started) * 1000)
        entry.pop("_recorder", None)
        entry["spans"] = recorder.spans()
        entry["usage"] = recorder.totals()
