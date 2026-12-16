"""Verbatim copy of the 8010 ticket-record builder (repository-root ``ingest.py``).

Everything below the marker line is copied unchanged from ``ingest.py`` so that 8022
builds exactly the per-chunk metadata the 8010 index stores. Do not edit those
definitions here: change ``ingest.py`` and copy again. ``tests/test_legacy8010_parity.py``
fails when the two drift. Only the imports above the marker are adapted.
"""

import re
from datetime import datetime

from .textclean import clean_text, clean_error_text, extract_fix_block

# ingest._own_markers() reads jirabot.COMMENT_MARKERS = (MARKER, TEMPLATE_MARKER).
_COMMENT_MARKERS = ("FA-SUGGESTION", "FA-RESOLUTION-FORMAT")


def _own_markers() -> tuple:
    return _COMMENT_MARKERS


# ── copied from ingest.py ── (do not edit below)

# Structured fields to extract from ticket descriptions (ORDER_FALLOUT format)
_STRUCTURED_FIELDS = [
    "Order Reason", "Order Type", "Step", "Failed Step",
    "Error Description", "Error Code", "Sub Type", "Order Sub Type",
    "Service Type", "Action",
]


# Fields whose value is an ERROR in the canonical 'code | message' form that
# errormatch._CODE_RE keys on (e.g. '14081 | Plan instance already cancelled').
# They need their own handling for three reasons, all of which silently discarded
# the error code before:
#   1. the value legitimately CONTAINS '|', so the generic matcher's table-cell
#      terminator truncated it to the bare code;
#   2. that bare code then looked like a pure number and was dropped by the guard
#      that (correctly) discards order/account IDs;
#   3. clean_text strips 6+ digit runs (MSISDNs / order numbers), which would eat a
#      6-digit error code — _CODE_RE accepts 1-6 digits.
# The code is the sharpest discriminator in the whole corpus, so it must survive.
_ERROR_FIELDS = {"Error Description", "Error Code"}


def _clean(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\r\n|\r', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _to_epoch(s: str) -> float:
    """Jira datetime ('2026-06-04T19:40:12.345+0530') -> epoch seconds, for
    recency sorting. Returns 0.0 if unparseable."""
    if not s:
        return 0.0
    try:
        # Normalize the '+0530' offset to '+05:30' so fromisoformat accepts it.
        s2 = re.sub(r'([+-]\d{2})(\d{2})$', r'\1:\2', s.strip())
        return datetime.fromisoformat(s2).timestamp()
    except Exception:
        return 0.0


def _clean_for_embed(text: str) -> str:
    """Strip MSISDNs, order numbers, Salesforce IDs, emoji/mojibake and markup —
    keep step/error context. Delegates to the shared canonical cleaner so ingest
    and search normalize identically."""
    return clean_text(text)


def _parse_structured_fields(desc: str) -> dict:
    """{field: value} for the structured labels found in a ticket description.
    Handles Jira wiki markup bold (*Field:*), plain text, and table cells. Pure
    numbers are skipped (they're order/account IDs, not meaningful text).

    Each VALUE goes through the canonical cleaner, exactly like step and error do.
    These values are embedded (they become desc_fields inside the step vector) and
    compared as categories, so an MSISDN / order number / Salesforce ID left inside
    one ticket's Order Reason splits it away from its own same-failure siblings —
    the split-cluster failure textclean.clean_text exists to prevent. The query side
    already cleans (search._grab_field -> _clean_query -> clean_text), so cleaning
    here is what makes the two sides symmetric.

    Cleaned per-value, never on the joined block: clean_text collapses whitespace,
    which would flatten the 'Field: value\\nField: value' layout that the step
    embedding and the display text both depend on."""
    out: dict = {}
    for field in _STRUCTURED_FIELDS:
        is_err = field in _ERROR_FIELDS
        if is_err:
            # Error values contain '|' themselves ('14081 | Plan instance already
            # cancelled'), so stop at END OF LINE rather than at the first pipe —
            # otherwise the message is thrown away and only the bare code survives.
            pattern = (rf'(?:^|\n|\|)\s*\*?{re.escape(field)}\*?\s*[:\|]'
                       rf'\s*\*?([^*\n]{{1,200}}?)\s*(?:$|\n)')
        else:
            # Matches: *Order Reason:* value  |  Order Reason: value  |  | Order Reason | value |
            pattern = (rf'(?:^|\n|\|)\s*\*?{re.escape(field)}\*?\s*[:\|]'
                       rf'\s*\*?([^*\n\|]{{1,200}}?)\*?\s*(?:\||$|\n)')
        m = re.search(pattern, desc, re.IGNORECASE | re.MULTILINE)
        if not m:
            continue
        val = clean_error_text(m.group(1)) if is_err else clean_text(m.group(1))
        if not val:
            continue
        # A bare number is an order/account ID in every field EXCEPT the error ones,
        # where the code alone ('Error Code: 14081') is the meaningful content.
        if re.fullmatch(r'\d+', val) and not is_err:
            continue
        out[field] = val
    return out


# Authors whose comments are automated noise — never real workarounds
_BOT_AUTHORS = {"sac bot", "automation for jira"}


def _is_bot(display_name: str) -> bool:
    return display_name.lower().strip() in _BOT_AUTHORS


def _is_own_comment(body: str) -> bool:
    """True for a comment FalloutAssist itself posted — the suggested workaround or the
    resolution-format reminder.

    Neither may ever be ingested as a resolution. The suggestion is a COPY of some other
    ticket's fix, so indexing it would let one resolution breed duplicates that vote for
    each other; the reminder is a blank table, which would index as a well-formed
    resolution containing nothing. Matched on the footer marker rather than the author
    name because the bot posts under whatever Jira service account is configured, which
    _BOT_AUTHORS cannot know in advance."""
    return any(m in (body or "") for m in _own_markers())


def _extract_error_context(issue) -> str:
    """Pull error description from two sources:
    1. PR_Error_Description in SAC BOT comments (e.g. '14081 | Plan instance already cancelled')
    2. Error Description field in the ticket description (for errors not logged by SAC BOT)
    Both are embedded into every chunk so searching by error text finds the right resolution."""
    # Source 1: SAC BOT PR_Error_Description field
    comments = issue.fields.comment.comments if issue.fields.comment else []
    for c in reversed(comments):
        if c.author.displayName.lower().strip() != "sac bot":
            continue
        if not c.body:
            continue
        for line in c.body.splitlines():
            if "PR_Error_Description" in line:
                parts = line.split(":", 1)
                if len(parts) == 2:
                    # Same canonical cleaner as Source 2 and the query side, so
                    # the identical error never embeds two different ways. The
                    # error-aware variant keeps the leading 'code |' — plain
                    # clean_text would erase a 6-digit code as an order number.
                    err = clean_error_text(parts[1])
                    if err:
                        return err

    # Source 2: Description field — handles errors SAC BOT doesn't log (e.g. Asurion errors)
    desc = getattr(issue.fields, 'description', '') or ''
    if isinstance(desc, str) and desc.strip() and not desc.strip().startswith('{'):
        # Read the labelled fields through the structured parser, so the description is
        # parsed ONE way everywhere and the 'code | message' form survives. The old
        # line scan below required 20+ chars and didn't match an 'Error Code' label at
        # all, so a bare 'Error Code: 14081' reached neither the error collection nor
        # the step vector — the code is the sharpest signal we have, so it must.
        struct = _parse_structured_fields(desc)
        for f in ("Error Description", "Error Code"):
            if struct.get(f):
                return struct[f]
        # Fallback: an error stated without a label the parser recognises. Kept at 20+
        # chars because an unlabelled short fragment is far more likely to be noise.
        for line in desc.splitlines():
            line = line.strip().strip('*').strip()
            m = re.search(r'Error(?:\s+Description)?\s*[:\|]\s*(.{20,300})', line, re.IGNORECASE)
            if m:
                return clean_error_text(m.group(1))

    return ""


# Statuses that mean the ticket reached a resolved/terminal state.
_RESOLVED_STATUSES = {"resolved", "closed", "done", "cancelled", "canceled",
                      "complete", "completed"}


# How close (seconds) a comment must be to the resolution event to count as the
# resolution comment. The user's observation: the real fix is commented within a
# couple of minutes of the ticket being resolved.
_RESOLUTION_WINDOW_SECONDS = 120  # ±2 min


# A bare acknowledgement with no resolution content — never the real fix, even from
# the assignee.
_BARE_CLOSER = re.compile(
    r'(?i)^\s*(done|fixed|ok|okay|n/?a|closing|closed|resolved|thanks?|ty|noted)[.! ]*$')


# A routing/meta note (a lead tagging who actually worked the ticket, e.g. "This
# ticket is worked by <name>, the actual shift assignee") — carries no fix, so it
# must never be stored as the resolution. Kept specific so a genuine fix that merely
# mentions reassignment isn't dropped.
_META_NOTE = re.compile(
    r'(?i)(this (ticket|issue) is (being )?(worked|handled) by|shift assignee|actual (shift )?assignee)')


def _resolution_event(issue):
    """From the issue changelog, find WHEN the ticket was resolved and WHO did it.

    Looks for the most recent history entry that either sets a non-empty resolution
    or moves status into a terminal state (_RESOLVED_STATUSES). Taking the *most
    recent* such transition handles reopen→reclose correctly.

    Returns (epoch_seconds, resolver_display_name), or (None, None) when there's no
    changelog (e.g. it wasn't expanded) or no resolving transition."""
    changelog = getattr(issue, "changelog", None)
    histories = getattr(changelog, "histories", None) if changelog else None
    if not histories:
        return None, None

    best_epoch = None
    best_author = None
    for h in histories:
        items = getattr(h, "items", []) or []
        resolved_here = False
        for it in items:
            field  = (getattr(it, "field", "") or "").lower()
            to_str = (getattr(it, "toString", "") or "").strip()
            if field == "resolution" and to_str:
                resolved_here = True
                break
            if field == "status" and to_str.lower() in _RESOLVED_STATUSES:
                resolved_here = True
                break
        if not resolved_here:
            continue
        ep = _to_epoch(getattr(h, "created", "") or "")
        if best_epoch is None or ep >= best_epoch:
            best_epoch  = ep
            author      = getattr(h, "author", None)
            best_author = getattr(author, "displayName", None)
    return best_epoch, best_author


def _get_resolution_comments(issue) -> list[dict]:
    """Return the ticket's actual resolution comment(s) — the work done by the
    ticket's ASSIGNEE, anchored to the moment the ticket was resolved.

    Why assignee-first: a lead often flips the status to Resolved and leaves only a
    meta-note ("This ticket is worked by <name>, the actual shift assignee"), so the
    changelog *resolver* is NOT a reliable source of the real fix. The engineer the
    ticket is assigned to is the one who worked it, so their own comment is the fix.

    Strategy:
      1. _resolution_event → when the ticket was resolved (and who flipped it).
      2. Prefer the ASSIGNEE's substantive comments, anchored to the resolution:
         those within ±2 min of the event, else the single one closest to it.
      3. If the assignee left no comment, fall back to the resolver's comment(s),
         then to any human — same anchoring. No changelog → last human comment.

    Pointer comments ('duplicate, refer to SAC-x') are KEPT — at search time the
    follow-reference logic resolves them to the referenced ticket's real fix.
    When a comment carries a === FIX === block, only that block is stored."""
    comments      = issue.fields.comment.comments if issue.fields.comment else []
    assignee      = getattr(issue.fields, "assignee", None)
    assignee_id   = getattr(assignee, "accountId", None)
    assignee_name = getattr(assignee, "displayName", None)

    def _is_assignee(c) -> bool:
        if assignee_id and getattr(c.author, "accountId", None) == assignee_id:
            return True
        if assignee_name and getattr(c.author, "displayName", None) == assignee_name:
            return True
        return False

    # Build the human-comment pool. A short comment is kept ONLY when it's the
    # assignee's and isn't a bare closer — the assignee's terse note during
    # resolution ("retried", "reprocessed", "re-triggered the step") IS the fix, and
    # the >40-char rule would otherwise discard it. Everyone else needs a substantive
    # body. "worked by <name> / shift assignee" routing notes are dropped outright.
    human = []
    for c in comments:
        if _is_bot(c.author.displayName):
            continue
        raw = (c.body or "").strip()
        if not raw or _META_NOTE.search(raw) or _is_own_comment(raw):
            continue
        is_asg      = _is_assignee(c)
        substantive = len(raw) > 40
        short_asg   = is_asg and len(raw) >= 3 and not _BARE_CLOSER.match(raw)
        if not (substantive or short_asg):
            continue
        human.append({
            "author":      c.author.displayName,
            "body":        extract_fix_block(_clean(c.body)),
            "epoch":       _to_epoch(getattr(c, "created", "") or ""),
            "is_assignee": is_asg,
        })
    if not human:
        return []

    event_epoch, event_author = _resolution_event(issue)

    def _anchor(cands: list) -> list:
        """Comment(s) from `cands` tied to the resolution moment: those within the
        ±window, else the single one closest to it; with no event, the last one."""
        if not cands:
            return []
        if event_epoch:
            within = [c for c in cands
                      if abs(c["epoch"] - event_epoch) <= _RESOLUTION_WINDOW_SECONDS]
            if within:
                within.sort(key=lambda c: c["epoch"])
                return within
            return [min(cands, key=lambda c: abs(c["epoch"] - event_epoch))]
        return cands[-1:]

    # Prefer the ASSIGNEE — the engineer who actually worked the ticket. A lead may
    # have flipped the status and left only a meta-note ("worked by <assignee>"), so
    # the changelog resolver is not a reliable source; the assignee's own comment is.
    assignee_cmts = [c for c in human if c["is_assignee"]]
    if assignee_cmts:
        return _anchor(assignee_cmts)

    # Assignee left no substantive comment → fall back to whoever resolved it, then
    # to any human, anchored to the resolution moment.
    resolver = [c for c in human if event_author and c["author"] == event_author]
    return _anchor(resolver if resolver else human)

