"""Export FalloutAssist's cleaned Jira resolutions to Synapt as SOP documents.

Input is the ticket metadata the 8010 ingest already produced (vectordb.all_chunks →
meta): normalized step / error / order fields, the assignee's resolution with only its
`=== FIX ===` block kept, pointer comments resolved, and the 8-field table split into
wa_* fields. This module does NOT re-derive any of that; it only

  1. picks the best resolution per ticket,
  2. scrubs instance identifiers out of the free text (placeholders, not deletion, so a
     SOQL statement still reads correctly),
  3. renders one SOP document per ticket in a fixed shape, and
  4. builds the trident_ingest arguments (document_type=sop, has_ttl=false).

Dry run (default) writes the documents + a manifest locally. --push sends them, and
only documents whose content changed since the last push (manifest hash), so re-runs
are incremental like the 8010 ingest.

  python -m falloutassist_next.synapt_export records.json out_dir           # dry run
  python -m falloutassist_next.synapt_export records.json out_dir --push    # writes to Synapt
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# ── scrubbing ───────────────────────────────────────────────────────────────
# Order matters: emails and URLs first (they contain digits/IDs), then Salesforce IDs,
# then long digit runs. 1-5 digit numbers survive — they are error codes and steps.
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_SF_URL = re.compile(r"https?://[\w.-]*(?:force|salesforce)\.com/\S*", re.I)
_SF_ID = re.compile(r"(?<![A-Za-z0-9])(?=[A-Za-z0-9]*\d[A-Za-z0-9]*\d)"
                    r"(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{15}(?:[A-Za-z0-9]{3})?(?![A-Za-z0-9])")
# (?<![A-Z]-) keeps Jira keys such as SAC-234948 intact; any other hyphenated number
# (account "123456-20003557") is still scrubbed.
_LONG_NUM = re.compile(r"(?<![A-Z]-)(?<!\d)\d{6,}(?![0-9])")
# The team's 8-field table pasted as text: "|Cause|...| |Solution applied|...|".
_TABLE_TEXT = re.compile(r"\|\s*(?:Cause|Solution applied|System modified|MSISDN|BAN)\s*\|", re.I)
_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def scrub(text: str) -> str:
    if not text:
        return ""
    text = _EMAIL.sub("<EMAIL>", text)
    text = _SF_URL.sub("<SALESFORCE_URL>", text)
    text = _IP.sub("<IP>", text)
    text = _SF_ID.sub("<SF_ID>", text)
    text = _LONG_NUM.sub("<NUMBER>", text)
    return text


# ── resolution parsing ──────────────────────────────────────────────────────
_FIX = re.compile(r"===\s*FIX\s*===\s*(.*?)\s*(?:===\s*END\s*===|$)", re.I | re.S)
_CAUSE = re.compile(r"^\s*(?:root\s*cause|rca|cause)\s*[:\-]\s*(.+)$", re.I)
_STEP = re.compile(r"^\s*(?:#+|\d+[.)]|[*\-•])\s+(.+)$")


def parse_resolution(body: str) -> tuple[str, list[str], str]:
    """(cause, ordered steps, leftover prose) from a stored resolution comment."""
    m = _FIX.search(body or "")
    inner = m.group(1) if m else (body or "")
    cause, steps, prose = "", [], []
    for line in inner.splitlines():
        if not line.strip():
            continue
        c = _CAUSE.match(line)
        if c and not cause:
            cause = c.group(1).strip()
            continue
        s = _STEP.match(line)
        if s:
            steps.append(s.group(1).strip())
        else:
            prose.append(line.strip())
    return cause, steps, " ".join(prose).strip()


def _error_code(error: str) -> tuple[str, str]:
    m = re.match(r"^\s*(\d{1,6})\s*\|\s*(.*)$", error or "")
    return (m.group(1), m.group(2).strip()) if m else ("", (error or "").strip())


# ── selection ───────────────────────────────────────────────────────────────
def _quality(meta: dict) -> float:
    body = meta.get("comment_body", "") or ""
    _, steps, prose = parse_resolution(body)
    score = 2.0 * min(len(steps), 5) + (3 if "=== FIX ===" in body else 0)
    score += 2 if meta.get("wa_solution") else 0
    score += 1 if str(meta.get("is_assignee")) == "True" else 0
    return score + min(len(prose), 400) / 200


# FalloutAssist's own Jira comments (the 8012 LangGraph bot and the 8010 bot). The
# 8010 index only recognizes the older bot's markers, so the newer bot's comment can
# sit in comment_body as if it were the engineer's resolution. It is never a fix.
_BOT_COMMENT = re.compile(
    r"No fix is suggested|Human review required|Copy resolution format|"
    r"How this was calculated|:801[02]/|/resolution/eyJ|/api/jira-feedback|"
    r"Suggested workaround \(FalloutAssist\)|\{color:#", re.I)


def is_bot_comment(body: str) -> bool:
    return bool(_BOT_COMMENT.search(body or ""))


def best_per_ticket(metas: list[dict]) -> list[dict]:
    """Best comment per ticket; a human comment always beats a bot comment."""
    best: dict[str, dict] = {}

    def rank(m):
        return (not is_bot_comment(m.get("comment_body", "")), _quality(m))

    for m in metas:
        key = m.get("key")
        if not key or m.get("source", "ticket") != "ticket":
            continue
        if key not in best or rank(m) > rank(best[key]):
            best[key] = m
    return list(best.values())


def usable(meta: dict) -> tuple[bool, str]:
    """Only resolutions that tell an engineer what to do are worth a Synapt SOP."""
    if not (meta.get("step") or meta.get("error")):
        return False, "no failure signature"
    if is_bot_comment(meta.get("comment_body", "")):
        return False, "only FalloutAssist bot comments, no human resolution"
    cause, steps, prose = parse_resolution(meta.get("comment_body", ""))
    if not steps and not meta.get("wa_solution") and len(prose) < 40:
        return False, "no actionable resolution"
    return True, ""


# ── rendering ───────────────────────────────────────────────────────────────
def _clip(text: str, cap: int | None) -> str:
    if cap is None or len(text) <= cap:
        return text
    return text[:cap].rsplit(" ", 1)[0].rstrip(" ,;:") + " …"


# Progressively tighter layouts, tried in order until the document fits one chunk.
# The failure signature and the workaround steps are never cut.
_FIT_LEVELS = [
    {"notes": None, "cause": None, "title_err": 90, "extra": True},
    {"notes": 250, "cause": None, "title_err": 60, "extra": True},
    {"notes": 0, "cause": 300, "title_err": 40, "extra": True},
    {"notes": 0, "cause": 160, "title_err": 0, "extra": False},
]


def render(meta: dict) -> str:
    """Render the SOP, tightening optional parts until it fits CONTENT_BUDGET."""
    doc = ""
    for level in _FIT_LEVELS:
        doc = _render(meta, **level)
        if len(doc) <= CONTENT_BUDGET:
            return doc
    return doc        # still long: export() flags it (it will span two chunks)


def _render(meta: dict, notes: int | None, cause: int | None, title_err: int,
            extra: bool) -> str:
    notes_cap, cause_cap, show_extra = notes, cause, extra
    code, message = _error_code(meta.get("error", ""))
    # Free text is scrubbed; the failure signature was already normalized by the
    # 8010 ingest (clean_text / clean_error_text), which keeps 1-6 digit error codes.
    cause, steps, prose = parse_resolution(meta.get("comment_body", ""))
    cause = scrub(cause or meta.get("wa_cause", ""))
    if not steps and meta.get("wa_solution"):
        steps = [s.strip() for s in re.split(r"\n+|(?<=\.)\s+(?=[A-Z])", meta["wa_solution"]) if s.strip()]
    if _TABLE_TEXT.search(prose):
        # The table's content rows are already in wa_*; its identifier rows (BAN,
        # MSISDN) must not travel. Use the parsed fields, drop the raw text — except
        # that the stored wa_solution is sometimes cut short, so prefer the table's own
        # "Solution applied" cell when it says more.
        cells = {k.strip().lower(): v.strip() for k, v in
                 re.findall(r"\|\s*([^|]+?)\s*\|\s*([^|]*?)\s*\|", prose)}
        solution = (meta.get("wa_solution") or "").strip()
        if len(cells.get("solution applied", "")) > len(solution):
            solution = cells["solution applied"]
        prose = ""
        if solution and solution.lower() not in " ".join(steps).lower():
            steps = steps or [solution]
            if steps != [solution]:
                prose = solution
    steps, prose = [scrub(x) for x in steps], scrub(prose)
    # Notes that only repeat the steps add length, not information.
    if prose and steps and " ".join(steps).lower()[:80] in prose.lower():
        prose = ""
    prose = _clip(prose, notes_cap) if notes_cap != 0 else ""
    cause = _clip(cause, cause_cap)
    step_name = meta.get("step", "").strip()
    title = f"{step_name or 'Order fallout'} — {_clip(message, title_err) if title_err else ''}".strip(" —")
    resolved = ""
    if meta.get("updated_ts"):
        resolved = datetime.fromtimestamp(float(meta["updated_ts"]), timezone.utc).strftime("%Y-%m-%d")

    lines = [f"# Order fallout workaround: {title}", "",
             "## Failure signature",
             f"- Failed Step: {step_name or 'not recorded'}",
             f"- Error: {message or 'not recorded'}"]
    if code:
        lines.append(f"- Error Code: {code}")
    for label, field in (("Order Type", "order_type"), ("Order Reason", "order_reason")):
        if meta.get(field):
            lines.append(f"- {label}: {meta[field]}")
    if cause:
        lines += ["", "## Cause", cause]
    lines += ["", "## Workaround steps"]
    if steps:
        lines += [f"{i}. {s}" for i, s in enumerate(steps, 1)]
    else:
        # Prose IS the workaround here, so it is never dropped — only the full text.
        lines.append(scrub(parse_resolution(meta.get("comment_body", ""))[2]) or prose)
    if steps and prose:
        lines += ["", "## Notes", prose]
    extra = [(label, scrub(meta.get(f))) for label, f in (("System modified", "wa_system"),
                                                    ("Customer action", "wa_customer"),
                                                    ("Category", "wa_category"))
             if meta.get(f) and show_extra]
    if extra:
        lines += ["", "## Additional details"] + [f"- {k}: {v}" for k, v in extra]
    lines += ["", "## Source",
              f"- Jira ticket: {meta.get('key')} ({meta.get('url', '')})",
              f"- Status: {meta.get('status', '')}" + (f", last updated {resolved}" if resolved else "")]
    return "\n".join(lines).strip() + "\n"


# One ticket = one chunk, as in the 8010 index: a split would put the failure signature
# and the workaround steps in different chunks, so a search that matches the error
# could return a chunk without the fix. Values from Synapt's ingest form: types are
# recursive | fixed_size | contextual | document_structure | semantic | sentence_window,
# size is capped at 1024 and overlap at 128 there (defaults 512 / 64).
# document_structure is deliberately NOT used: it splits on our "##" headings.
CHUNKING = {"chunking_type": "fixed_size", "chunk_size": 1024, "chunk_overlap": 0}
# Measured in the 20-ticket pilot: chunk_size counts CHARACTERS, and Synapt prepends
# its own header ("# <uuid>_<uuid>.md\n\n## Page 1\n\n", ~95 chars) before chunking.
# So a document must stay under ~1024 - 95 to remain one chunk; 900 leaves margin.
CHUNK_CHAR_BUDGET = 1024
SYNAPT_HEADER_CHARS = 110
CONTENT_BUDGET = CHUNK_CHAR_BUDGET - SYNAPT_HEADER_CHARS - 14   # 900


# Fixed graph schema. Without it the extractor invented types per document (pilot: 20
# identical-shape tickets gave 14 JiraTicket, 9 FailureSignature, one-off types such as
# FailedStepError). Synapt stores these on the provider (Create Provider form); they are
# also sent with each ingest so the shape holds even if the provider was made without.
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "docs" / "synapt-provider-schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text("utf-8"))


def ingest_args(meta: dict, content: str, extraction_mode: str = "precise") -> dict:
    return {"connector_type": "content", "document_type": "sop",
            "filename": f"{meta['key']}.md", "content": content,
            "has_ttl": False, "extraction_mode": extraction_mode,
            "entity_types": json.dumps(SCHEMA["entity_types"]),
            "relationship_types": json.dumps(SCHEMA["relationship_types"]), **CHUNKING}


def content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


_RETRY_AFTER = re.compile(r"429.*?retry after (\d+)\s*second", re.I | re.S)


def _ingest_with_backoff(client, args: dict, max_waits: int = 10, sleep=None):
    """trident_ingest, waiting out Synapt's per-agent ingest rate limit (it answers
    429 'Retry after N seconds' after a handful of documents per minute)."""
    import time
    sleep = sleep or time.sleep
    for attempt in range(max_waits + 1):
        try:
            return client.call("trident_ingest", args, allow_write=True)
        except Exception as exc:
            m = _RETRY_AFTER.search(str(exc))
            if not m or attempt == max_waits:
                raise
            wait = int(m.group(1)) + 2
            print(f"  rate limited on {args.get('filename')}; waiting {wait}s", flush=True)
            sleep(wait)


# ── CLI ─────────────────────────────────────────────────────────────────────
def export(records: list[dict], out_dir: Path, push: bool = False,
           new_only: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir = out_dir / "docs"
    docs_dir.mkdir(exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {}
    report = {"tickets": 0, "written": 0, "skipped": {}, "unchanged": 0, "pushed": 0,
              "changed_not_sent": [], "over_chunk_budget": [], "errors": []}
    client = None
    if push:
        from .synapt import SynaptClient
        client = SynaptClient()
    for meta in best_per_ticket(records):
        report["tickets"] += 1
        ok, why = usable(meta)
        if not ok:
            report["skipped"][why] = report["skipped"].get(why, 0) + 1
            continue
        content = render(meta)
        digest = content_hash(content)
        (docs_dir / f"{meta['key']}.md").write_text(content, encoding="utf-8")
        report["written"] += 1
        if len(content) > CONTENT_BUDGET:
            report["over_chunk_budget"].append(f"{meta['key']} ({len(content)} chars)")
        entry = manifest.get(meta["key"], {})
        if entry.get("hash") == digest and entry.get("pushed"):
            report["unchanged"] += 1
            continue
        if new_only and entry.get("pushed"):
            # Already in Synapt with a different text. Synapt cannot replace a
            # document, so a re-send would leave two versions; count it instead.
            report["changed_not_sent"].append(meta["key"])
            continue
        entry = {"hash": digest, "pushed": entry.get("pushed", False) and entry.get("hash") == digest}
        if client is not None:
            try:
                out = _ingest_with_backoff(client, ingest_args(meta, content))
                entry.update(pushed=True, job=out, at=datetime.now(timezone.utc).isoformat())
                report["pushed"] += 1
            except Exception as exc:  # keep going; report per ticket
                report["errors"].append(f"{meta['key']}: {exc}")
                if "has no access" in str(exc) or "HTTP 401" in str(exc) or "HTTP 403" in str(exc):
                    # A missing grant fails every document the same way: stop, don't
                    # hammer the rate-limited endpoint. Unpushed docs stay unpushed.
                    report["errors"].append("stopped: the Synapt client lacks ingest access")
                    manifest[meta["key"]] = entry
                    break
        manifest[meta["key"]] = entry
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    sample = next(iter(sorted(docs_dir.glob("*.md"))), None)
    if sample:
        args = ingest_args({"key": sample.stem}, "<document text>")
        (out_dir / "ingest_args_example.json").write_text(json.dumps(args, indent=1), "utf-8")
    return report


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1
    records = json.loads(Path(argv[0]).read_text("utf-8"))
    report = export(records, Path(argv[1]), push="--push" in argv)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
