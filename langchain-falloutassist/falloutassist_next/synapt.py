"""Read-only client for the Synapt Context Substrate MCP server (trident_* tools).

Connection contract (from the Synapt team):
  SYNAPT_MCP_URL       https://beta.synapt.ai/api/mcp
  token endpoint       SYNAPT_MCP_URL + /generate_token  (client_id + client_secret)
  SYNAPT_PROVIDER_ID   the context provider to scope every tool call to

Transport, as Synapt's own web console uses it: a stateless JSON-RPC 2.0 POST to
SYNAPT_MCP_URL with ``Authorization: Bearer <token>``; the reply is either plain JSON
or Server-Sent Events (``data: {...}`` lines). If the server ever insists on an MCP
session, the client performs ``initialize`` once and replays the session header.

Only read tools are exposed by default; write tools (trident_create_*, trident_ingest,
trident_feedback) are refused unless ``allow_write=True`` is passed explicitly.

CLI (from the langchain-falloutassist folder):
  python -m falloutassist_next.synapt tools
  python -m falloutassist_next.synapt stats
  python -m falloutassist_next.synapt query "Failed Step: ... Error: ..."
  python -m falloutassist_next.synapt call trident_get_chunks '{"query": "..."}'
  python -m falloutassist_next.synapt verify "Failed Step: ...\\nError: ..."   # gated
"""

from __future__ import annotations

import itertools
import json
import os
import re
import sys
import threading
import time
from typing import Any

import httpx

from . import config as _config  # noqa: F401  (loads .env)

DEFAULT_MCP_URL = "https://beta.synapt.ai/api/mcp"
WRITE_TOOLS = frozenset({"trident_create_entity", "trident_create_concept",
                         "trident_create_relationship", "trident_ingest",
                         "trident_ingest_review", "trident_feedback"})
_TOKEN_MARGIN_SECONDS = 60


class SynaptError(RuntimeError):
    """A diagnostic that is safe to show: never contains the secret or the token."""


class SynaptUnavailable(SynaptError):
    failure_status = "unavailable"


class SynaptTimeout(SynaptError, TimeoutError):
    failure_status = "timeout"


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _verify():
    """TLS_CA_BUNDLE if set; else the OS trust store (corporate TLS inspection
    re-signs certificates with an internal CA that only the OS store knows)."""
    bundle = _env("TLS_CA_BUNDLE")
    if bundle:
        return bundle
    try:
        import ssl
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return True


def _parse_body(response: httpx.Response) -> dict:
    """JSON-RPC reply from a JSON or SSE body (last ``data:`` event wins)."""
    ctype = response.headers.get("content-type", "")
    text = response.text
    if "event-stream" in ctype or text.lstrip().startswith(("data:", "event:")):
        payloads = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
        payloads = [p for p in payloads if p]
        if not payloads:
            raise SynaptError("Synapt MCP returned an empty event stream.")
        return json.loads(payloads[-1])
    return response.json()


def _tool_payload(result: dict) -> Any:
    """Unwrap an MCP tools/call result into Python data: structuredContent first,
    else the text blocks parsed as JSON when they are JSON, else the joined text."""
    if result.get("isError"):
        text = " ".join(b.get("text", "") for b in result.get("content", []) if isinstance(b, dict))
        raise SynaptError(f"Synapt tool error: {text[:500] or 'unknown error'}")
    if result.get("structuredContent") is not None:
        return _unwrap(result["structuredContent"])
    texts = [b.get("text", "") for b in result.get("content", []) if isinstance(b, dict)
             and b.get("type", "text") == "text"]
    joined = "\n".join(t for t in texts if t)
    try:
        return _unwrap(json.loads(joined))
    except (TypeError, ValueError):
        return joined


def _unwrap(data: Any) -> Any:
    """Synapt wraps tool output as {"result": "<json string>"}; return the inner data."""
    if isinstance(data, dict) and set(data) == {"result"} and isinstance(data["result"], str):
        try:
            return json.loads(data["result"])
        except ValueError:
            return data["result"]
    return data


class SynaptClient:
    def __init__(self, mcp_url: str | None = None, client_id: str | None = None,
                 client_secret: str | None = None, provider_id: str | None = None,
                 timeout: float = 60.0, http: httpx.Client | None = None):
        def pick(value, name, default=""):
            # None means "read from the environment"; "" is an explicit empty value.
            return _env(name, default) if value is None else value.strip()
        self.mcp_url = pick(mcp_url, "SYNAPT_MCP_URL", DEFAULT_MCP_URL).rstrip("/")
        self.token_url = self.mcp_url + "/generate_token"
        self._client_id = pick(client_id, "SYNAPT_CLIENT_ID")
        self._client_secret = pick(client_secret, "SYNAPT_CLIENT_SECRET")
        self.provider_id = pick(provider_id, "SYNAPT_PROVIDER_ID")
        self.timeout = timeout
        self._token: str | None = None
        self._token_expiry = 0.0
        self._session_id: str | None = None
        self._task_id: str | None = None
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._http = http or httpx.Client(timeout=timeout, verify=_verify())

    # ── auth ────────────────────────────────────────────────────────────────
    def _fetch_token(self) -> None:
        if not self._client_id or not self._client_secret:
            raise SynaptUnavailable("Set SYNAPT_CLIENT_ID and SYNAPT_CLIENT_SECRET in .env.")
        creds = {"client_id": self._client_id, "client_secret": self._client_secret}
        try:
            resp = self._http.post(self.token_url, json=creds)
            if resp.status_code in (400, 415, 422):          # endpoint wants a form body
                resp = self._http.post(self.token_url, data=creds)
        except httpx.TimeoutException as exc:
            raise SynaptTimeout("Synapt token endpoint timed out.") from exc
        except httpx.RequestError as exc:
            raise SynaptUnavailable(f"Could not reach Synapt ({type(exc).__name__}).") from exc
        if resp.status_code in (401, 403):
            raise SynaptError(f"Synapt rejected the client credentials (HTTP {resp.status_code}). "
                              "Check SYNAPT_CLIENT_ID/SECRET and that the agent has an approved grant.")
        if resp.status_code >= 400:
            raise SynaptError(f"Synapt token request failed (HTTP {resp.status_code}).")
        body = resp.json() if "json" in resp.headers.get("content-type", "") else {}
        token = body.get("access_token") or body.get("token") or body.get("jwt")
        if not token and resp.text and " " not in resp.text.strip():
            token = resp.text.strip().strip('"')
        if not token:
            raise SynaptError(f"Synapt token response had no token (keys: {sorted(body)}).")
        ttl = float(body.get("expires_in") or 3600)
        self._token, self._token_expiry = token, time.time() + ttl

    def _bearer(self) -> str:
        if not self._token or time.time() > self._token_expiry - _TOKEN_MARGIN_SECONDS:
            self._fetch_token()
        return self._token  # type: ignore[return-value]

    # ── JSON-RPC ────────────────────────────────────────────────────────────
    def _rpc(self, method: str, params: dict | None = None, _retried: bool = False) -> dict:
        headers = {"Authorization": f"Bearer {self._bearer()}",
                   "Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        body = {"jsonrpc": "2.0", "id": next(self._ids), "method": method,
                "params": params or {}}
        try:
            resp = self._http.post(self.mcp_url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise SynaptTimeout(f"Synapt MCP {method} timed out.") from exc
        except httpx.RequestError as exc:
            raise SynaptUnavailable(f"Could not reach Synapt MCP ({type(exc).__name__}).") from exc
        if resp.status_code == 401 and not _retried:          # token revoked/expired early
            self._token = None
            return self._rpc(method, params, _retried=True)
        if resp.status_code in (400, 404) and not self._session_id and not _retried \
                and method != "initialize" and "session" in resp.text.lower():
            self._initialize()
            return self._rpc(method, params, _retried=True)
        if resp.status_code >= 400:
            raise SynaptError(f"Synapt MCP {method} failed (HTTP {resp.status_code}): "
                              f"{resp.text[:300]}")
        if resp.headers.get("mcp-session-id"):
            self._session_id = resp.headers["mcp-session-id"]
        reply = _parse_body(resp)
        if reply.get("error"):
            err = reply["error"]
            raise SynaptError(f"Synapt MCP {method} error {err.get('code')}: {err.get('message')}")
        return reply.get("result") or {}

    def _initialize(self) -> None:
        self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "falloutassist", "version": "1"}},
                  _retried=True)
        # A JSON-RPC notification: no id, and the server answers 202 with no body.
        headers = {"Authorization": f"Bearer {self._bearer()}",
                   "Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        try:
            self._http.post(self.mcp_url, headers=headers,
                            json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        except httpx.HTTPError:
            pass

    # ── tools ───────────────────────────────────────────────────────────────
    def list_tools(self) -> list[dict]:
        return self._rpc("tools/list").get("tools", [])

    def call(self, name: str, arguments: dict | None = None, *, allow_write: bool = False,
             scoped: bool = True) -> Any:
        if name in WRITE_TOOLS and not allow_write:
            raise SynaptError(f"{name} writes to Synapt; pass allow_write=True to use it.")
        args = dict(arguments or {})
        if scoped and self.provider_id:
            args.setdefault("provider_id", self.provider_id)
        with self._lock:
            if name != "pre_register" and scoped:
                args.setdefault("task_id", self._task())
            result = self._rpc("tools/call", {"name": name, "arguments": args})
        return _tool_payload(result)

    def _task(self) -> str:
        """Synapt requires every trident_* call to carry a task_id from pre_register.
        Registered once per client (caller holds self._lock)."""
        if not self._task_id:
            args = {"provider_id": self.provider_id}
            if self._client_id:
                args["client_id"] = self._client_id
            out = _tool_payload(self._rpc("tools/call", {"name": "pre_register",
                                                         "arguments": args}))
            task = out.get("task_id") if isinstance(out, dict) else None
            if not task:
                raise SynaptError(f"pre_register returned no task_id: {str(out)[:300]}")
            self._task_id = task
        return self._task_id

    # Convenience wrappers for the read tools FalloutAssist needs.
    def stats(self) -> Any:
        return self.call("trident_get_stats")

    def query(self, question: str, **kwargs) -> Any:
        """Grounded answer + confidence + source chunks + procedures (+ ticket labels)."""
        return self.call("trident_query", {"question": question, **kwargs})

    def context(self, question: str, **kwargs) -> Any:
        """Retrieval only (no generated answer) — the evidence trident_query grounds on."""
        return self.call("trident_context", {"question": question, **kwargs})

    def search(self, text: str, **kwargs) -> Any:
        return self.call("trident_search", {"query": text, **kwargs})

    def chunks(self, text: str, **kwargs) -> Any:
        return self.call("trident_get_chunks", {"query": text, **kwargs})

    def procedures(self, **kwargs) -> Any:
        return self.call("trident_get_procedures", kwargs)

    def close(self) -> None:
        self._http.close()


# ── Verified retrieval ──────────────────────────────────────────────────────
# Synapt ranks by meaning, so for an error it has never seen it returns the nearest
# document — a different error on the same step — and trident_query answers from it
# with high confidence (pilot: an unseen "77 | Wallet balance threshold…" error got the
# fix for "11 | Device not found" at confidence 0.84). FalloutAssist's rule is that a
# different error is a different failure, so every Synapt result must pass the same
# quality.same_failure check the app applies to all other sources. Only chunks are
# used (trident_get_chunks): the fix is the curated text we exported, never Synapt's
# generated answer.

_LABEL = r"^\s*(?:[-*]\s*)?{}\s*:\s*(.+?)\s*$"


def _label(text: str, name: str) -> str:
    m = re.search(_LABEL.format(re.escape(name)), text, re.M)
    return m.group(1).strip() if m else ""


# The exporter's fixed section names. Synapt re-renders documents inconsistently: the
# same heading arrives as "### Workaround steps" in one chunk and as a bare
# "Workaround steps" line in another, so sections are found by name, not by '#'.
_SECTIONS = ("Failure signature", "Cause", "Workaround steps", "Notes",
             "Additional details", "Source")
_HEADING = r"^[ \t]*#*[ \t]*(?:{})[ \t]*$"


def _section(text: str, heading: str) -> list[str]:
    any_heading = _HEADING.format("|".join(re.escape(h) for h in _SECTIONS))
    m = re.search(_HEADING.format(re.escape(heading)) + rf"(.*?)(?={any_heading}|\Z)",
                  text, re.M | re.S)
    if not m:
        return []
    lines = [re.sub(r"^\s*(?:\d+[.)]|[-*])\s+", "", ln).strip() for ln in m.group(1).splitlines()]
    return [ln for ln in lines if ln]


def parse_chunk(text: str) -> dict:
    """A chunk of an exported FalloutAssist SOP → the fields same_failure needs."""
    code, message = _label(text, "Error Code"), _label(text, "Error")
    ticket = re.search(r"Jira ticket:\s*([A-Z][A-Z0-9_]+-\d+)\s*\(([^)\s]+)\)", text)
    return {
        "key": ticket.group(1) if ticket else "",
        "url": ticket.group(2) if ticket else "",
        "step": _label(text, "Failed Step"),
        "error": f"{code} | {message}" if code and message else message,
        "order_type": _label(text, "Order Type"),
        "order_reason": _label(text, "Order Reason"),
        "cause": " ".join(_section(text, "Cause")),
        "steps": _section(text, "Workaround steps"),
    }


def _mismatch_reason(step: str, error: str, source: dict, context: dict) -> str:
    from .history import extract_error_code
    from .quality import _failure_text
    if not source.get("step") or not source.get("error"):
        return "not a FalloutAssist workaround document"
    if _failure_text(step) != _failure_text(source["step"]):
        return "different failed step"
    if extract_error_code(error) != extract_error_code(source["error"]):
        return "different error code"
    if _failure_text(error) != _failure_text(source["error"]):
        return "different error message"
    return "order type or reason does not match"


def verified_workarounds(query_text: str, client: "SynaptClient | None" = None,
                         top_k: int = 8, context: dict | None = None) -> dict:
    """Synapt candidates for a failure, kept only when they are the SAME failure.

    status: "match"              at least one source passed same_failure
            "no_match"           Synapt returned results, none for this failure
            "unstructured_query" no Failed Step + Error in the query, so nothing can be
                                 verified; candidates are returned unverified only
    """
    from .history import field, parse_failure
    from .quality import same_failure

    step, error = parse_failure(query_text)
    # The workflow passes its own _query_context (it knows more label spellings);
    # standalone callers get the plain labels.
    context = context if context is not None else {
        "order_type": field(query_text, "Order Type"),
        "order_reason": field(query_text, "Order Reason")}
    c = client or globals()["client"]()
    probe = f"Failed Step: {step}\nError: {error}" if step and error else query_text
    hits = c.chunks(probe, top_k=top_k) or []
    matches, rejected, seen = [], [], set()
    for rank, hit in enumerate(hits if isinstance(hits, list) else [], 1):
        source = parse_chunk(hit.get("text", ""))
        ident = source["key"] or hit.get("chunk_id")
        if ident in seen:
            continue
        seen.add(ident)
        # trident_get_chunks returns no score; its order is the ranking.
        source.update(synapt_rank=rank, chunk_id=hit.get("chunk_id"))
        if step and error and same_failure(step, error, source, context):
            matches.append(source)
        else:
            reason = (_mismatch_reason(step, error, source, context) if step and error
                      else "query has no Failed Step and Error to verify against")
            rejected.append({"key": source["key"], "step": source["step"],
                             "error": source["error"], "reason": reason})
    status = ("unstructured_query" if not (step and error)
              else "match" if matches else "no_match")
    return {"status": status,
            "query": {"step": step, "error": error, **context},
            "matches": matches, "rejected": rejected}


_shared: SynaptClient | None = None
_shared_lock = threading.Lock()


def client() -> SynaptClient:
    """Process-wide client so the token is reused across graph runs."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = SynaptClient()
        return _shared


def configured() -> bool:
    return bool(_env("SYNAPT_CLIENT_ID") and _env("SYNAPT_CLIENT_SECRET")
                and _env("SYNAPT_PROVIDER_ID"))


def _main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    c = SynaptClient()
    cmd = argv[0]
    if cmd == "tools":
        for tool in c.list_tools():
            props = (tool.get("inputSchema") or {}).get("properties", {})
            req = (tool.get("inputSchema") or {}).get("required", [])
            print(f"{tool['name']}({', '.join(k + ('*' if k in req else '') for k in props)})")
        return 0
    if cmd == "schema-json":
        print(json.dumps(c.list_tools(), indent=2))
        return 0
    if cmd == "stats":
        out = c.stats()
    elif cmd == "query":
        out = c.query(" ".join(argv[1:]))
    elif cmd == "verify":
        out = verified_workarounds(" ".join(argv[1:]).replace("\\n", "\n"), client=c)
    elif cmd == "call":
        out = c.call(argv[1], json.loads(argv[2]) if len(argv) > 2 else {})
    else:
        print(__doc__)
        return 1
    print(out if isinstance(out, str) else json.dumps(out, indent=2, default=str)[:20000])
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
