"""Read-only, exact-reference lookup of other work on the same order, service or account.

This answers "what else is happening, or has happened, to this specific order?". It is
context, never a verified resolution: a shared reference does not prove a common cause.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from time import monotonic

from requests import HTTPError

from . import fallout_context as context

FIELDS = {"msisdn": "customfield_10860", "account": "customfield_13566", "order": "customfield_18164"}
LABELS = {"msisdn": ("MSISDN", "Service Number"), "account": ("BAN-CAN", "BAN CAN"),
          "order": ("Order Id", "SF Order ID", "Salesforce Order ID"), "order_number": ("Order Number",)}
TERMINAL = {"resolved", "closed", "cancelled", "canceled", "done"}
CANCELLED = {"cancelled", "canceled"}
NAMES = {"order": "Salesforce order", "order_number": "order number", "msisdn": "MSISDN", "account": "account"}
# Order references identify this order; an MSISDN identifies a service, which can be
# reassigned; an account can hold many unrelated orders.
STRENGTH = {"order": 3, "order_number": 3, "msisdn": 2, "account": 1}
RELATIONSHIP = {3: "same_order", 2: "same_service", 1: "same_account"}
PROJECT = re.compile(r"[A-Z][A-Z0-9_]{1,19}")


def _value(kind: str, raw) -> str:
    if isinstance(raw, dict):
        raw = raw.get("value")
    if isinstance(raw, float):
        raw = int(raw) if raw.is_integer() else ""
    value = str(raw or "").strip()
    if kind == "msisdn":
        value = value.removeprefix("+")
        return value if re.fullmatch(r"[0-9]{7,15}", value) else ""
    if kind == "account":
        return value if re.fullmatch(r"[0-9]{2,20}(?:-[0-9]{2,20})?", value) else ""
    if kind == "order":
        return value if re.fullmatch(r"801[A-Za-z0-9]{12}(?:[A-Za-z0-9]{3})?", value) else ""
    return value if re.fullmatch(r"[0-9]{4,20}", value) else ""


def identifiers(issue: dict) -> dict:
    fields = issue.get("fields") or {}
    description = context.text(fields.get("description"))
    values, origins, conflicts = {}, {}, []
    for name, labels in LABELS.items():
        raw = _value(name, fields.get(FIELDS.get(name, "")))
        fallback = _value(name, context.labelled(description, labels))
        if name == "order_number" and not fallback:
            match = re.search(r"\bOrder\s*:\s*([0-9]{4,20})\b", str(fields.get("summary") or ""), re.I)
            fallback = match[1] if match else ""
        if raw or fallback:
            values[name] = raw or fallback
            origins[name] = {"kind": "jira_field" if raw else "description_or_summary",
                             **({"field_id": FIELDS[name]} if raw else {})}
        if raw and fallback and raw != fallback:
            conflicts.append(name)
    return {"values": values, "origins": origins, "conflicts": conflicts}


def _phrase(value: str) -> str:
    # First quote for Jira text search, then encode as a JQL string literal.
    return json.dumps('"' + value + '"')


def _time(value) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", str(value or "").replace("Z", "+00:00")))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _human_comment(comment: dict) -> bool:
    from .quality import BOT_COMMENT_MARKERS, is_automatic_closure, is_salesforce_update_comment
    body = context.text(comment.get("body"))
    author = str((comment.get("author") or {}).get("displayName") or "").casefold()
    return bool(body.strip()) and author not in {"sac bot", "automation for jira"} and not (
        is_salesforce_update_comment(body) or is_automatic_closure(body)
        or any(marker in body for marker in BOT_COMMENT_MARKERS))


def _observation(jira, key: str, assignee: str, now: datetime) -> dict | None:
    """The latest human comment on a shortlisted ticket, attributed and age-labelled."""
    from .quality import resolution_text
    from .redact import scrub
    fetch = getattr(jira, "recent_comments", None)
    comments = fetch(key) if callable(fetch) else []
    if not isinstance(comments, list):
        return None
    for comment in sorted(comments, key=lambda item: str(item.get("created") or ""), reverse=True):
        if not _human_comment(comment):
            continue
        body = resolution_text(context.text(comment.get("body")))
        created = _time(comment.get("created"))
        author = comment.get("author") or {}
        return {"comment_id": str(comment.get("id") or ""),
                "author": scrub(str(author.get("displayName") or "unknown"))[:80],
                "author_role": "assignee" if assignee and author.get("accountId") == assignee else "other",
                "created_at": str(comment.get("created") or ""),
                "age_days": (now - created).days if created else None,
                "excerpt": " ".join(scrub(body).split())[:280]}
    return None


def _search(jira, scope: str, clauses: list[str], fallback: list[str], fields: str, limit: int) -> tuple[list[dict], str]:
    try:
        return jira._search(scope + "(" + " OR ".join([*clauses, *fallback]) + ") ORDER BY updated DESC",
                            fields, limit), "structured_and_text_fields"
    except HTTPError as exc:
        if exc.response is None or exc.response.status_code != 400:
            raise
        # Some sites do not expose a searcher for a custom field. One bounded text-search
        # retry still requires exact reference validation after the search.
        return jira._search(scope + "(" + " OR ".join(fallback) + ") ORDER BY updated DESC", fields, limit), "text_fields"


def lookup(jira, issue: dict, limit: int, *, projects: str = "SAC", history_days: int = 90,
           comment_limit: int = 3, identity_max_age_days: int = 365) -> dict:
    """Two bounded groups: accessible open tickets, and resolved/closed history in a window.

    Every returned ticket was validated against the exact reference values after the
    search; fuzzy text search alone is never enough. Absence of a match only means no
    accessible match in the checked scope, not that no other ticket exists.
    """
    started = monotonic()
    now = datetime.now(timezone.utc)
    extracted = (issue.get("ticket_context") or {}).get("identifiers") or {}
    reference = extracted.get("values") or {}
    conflicts = list(extracted.get("conflicts") or [])
    reference = {name: clean for name, value in reference.items() if name in LABELS and name not in conflicts
                 for clean in [_value(name, value)] if clean}
    scope_projects = [item.strip().upper() for item in str(projects or "SAC").split(",") if item.strip()]
    scope = {"projects": scope_projects, "open": True, "history_days": history_days,
             "visibility": "tickets visible to the FalloutAssist Jira account"}
    if not reference:
        return {"status": "skipped", "tickets": [], "history": [], "cancelled": [], "scope": scope,
                "reason": "No explicit order, MSISDN or account reference is available"
                          + (" (conflicting references were not used)." if conflicts else ".")}
    key = str(issue.get("key") or "")
    if not all(PROJECT.fullmatch(project) for project in scope_projects) or not re.fullmatch(r"[A-Z][A-Z0-9_]+-[1-9][0-9]*", key):
        return {"status": "skipped", "tickets": [], "history": [], "cancelled": [], "scope": scope,
                "reason": "Related-ticket lookup scope is not configured correctly."}
    clauses, fallback = [], []
    for name, value in reference.items():
        phrase = _phrase(value)
        fallback.append(f"(summary ~ {phrase} OR description ~ {phrase})")
        if name == "msisdn":
            clauses.append(f"cf[10860] = {value}")
        elif name in FIELDS:
            clauses.append(f"cf[{FIELDS[name].partition('_')[2]}] ~ {phrase}")
        else:
            clauses.extend([f"summary ~ {phrase}", f"description ~ {phrase}"])
    project_clause = "project in (" + ", ".join(scope_projects) + ")"
    fields = ",".join(["summary", "description", "status", "updated", "created", "assignee", "issuelinks",
                       *FIELDS.values(), *context.FIELDS.values()])
    candidate_limit = min(100, max(30, limit * 5))
    groups = {"open": f"{project_clause} AND statusCategory != Done AND key != {key} AND ",
              "history": f"{project_clause} AND statusCategory = Done AND updated >= -{int(history_days)}d AND key != {key} AND "}
    rows_by_group, errors, modes, checked = {}, [], set(), 0
    for group, jql in groups.items():
        try:
            rows, mode = _search(jira, jql, clauses, fallback, fields, candidate_limit)
            rows_by_group[group] = rows
            modes.add(mode)
            checked += len(rows)
        except Exception as exc:
            from .retrieval_routing import failure_status
            errors.append({"group": group, "status": failure_status(exc)})
            rows_by_group[group] = []
    my_step = context.text((issue.get("ticket_context") or {}).get("values", {}).get("step") or "")
    found, seen = [], set()
    for group, rows in rows_by_group.items():
        for row in rows:
            candidate_key = str(row.get("key") or "")
            data = row.get("fields") or {}
            if not re.fullmatch(r"[A-Z][A-Z0-9_]+-[1-9][0-9]*", candidate_key) or candidate_key in seen or candidate_key == key:
                continue
            if candidate_key.split("-")[0] not in scope_projects:
                continue
            theirs = identifiers(row)
            their_values = theirs["values"]
            matches = [name for name, value in reference.items() if value == their_values.get(name)]
            if not matches:
                continue  # Text search hits without an exact reference match are not related work.
            seen.add(candidate_key)
            status = data.get("status") or {}
            name = str(status.get("name") or "Unknown")
            category = str((status.get("statusCategory") or {}).get("key") or "").casefold()
            is_open = not (name.casefold() in TERMINAL or category == "done")
            strength = max(STRENGTH[item] for item in matches)
            differs = [item for item in ("order", "order_number", "msisdn", "account")
                       if item not in matches and reference.get(item) and their_values.get(item)
                       and their_values[item] != reference[item]]
            updated = _time(data.get("updated"))
            age = (now - updated).days if updated else None
            stale = []
            if strength < 3 and age is not None and age > identity_max_age_days:
                stale.append(f"Last updated {age} days ago; the {NAMES[matches[0]]} may now belong to a different customer or order")
            links = []
            for link in data.get("issuelinks") or []:
                other = (link.get("inwardIssue") or link.get("outwardIssue") or {}).get("key")
                if other == key:
                    kind = link.get("type") or {}
                    links.append(kind.get("inward") if link.get("inwardIssue") else kind.get("outward") or kind.get("name") or "linked")
            label = "same " + " and ".join(NAMES[item] for item in sorted(matches, key=lambda item: -STRENGTH[item]))
            if differs:
                label += " (different " + ", ".join(NAMES[item] for item in differs) + ")"
            their_step = context._value(data.get(context.FIELDS["step"])) or ""
            found.append({
                "key": candidate_key, "url": jira.base_url().rstrip("/") + "/browse/" + candidate_key,
                "status": name, "status_category": "open" if is_open else ("cancelled" if name.casefold() in CANCELLED else "done"),
                "matched_on": matches, "relationship": RELATIONSHIP[strength], "relationship_label": label,
                "differs_on": differs, "conflicts": theirs["conflicts"], "updated_at": str(data.get("updated") or ""),
                "summary": " ".join(str(data.get("summary") or "").split())[:160],
                "failure_step": their_step[:200],
                "same_failed_step": bool(my_step and their_step and my_step.casefold().strip() == their_step.casefold().strip()),
                "linked_to_current": links, "may_be_stale": bool(stale), "stale_reason": "; ".join(stale),
                "_assignee": ((data.get("assignee") or {}).get("accountId") or ""), "_strength": strength})
    # Strongest relationship first, then most recent. Only a bounded shortlist gets comments,
    # and account-only matches never do.
    found.sort(key=lambda item: (-item["_strength"], -(_time(item["updated_at"]) or datetime.min.replace(tzinfo=timezone.utc)).timestamp()))
    fetched = 0
    from .execution import remaining
    for item in found:
        if fetched >= comment_limit or item["_strength"] < 2:
            continue
        try:
            if remaining(30) < 3:
                break
            observation = _observation(jira, item["key"], item["_assignee"], now)
        except TimeoutError:
            break
        except Exception as exc:
            from .retrieval_routing import failure_status
            errors.append({"group": "comments", "key": item["key"], "status": failure_status(exc)})
            continue
        fetched += 1
        if observation:
            if (observation["age_days"] or 0) > 7 or (
                    (_time(item["updated_at"]) or now) - (_time(observation["created_at"]) or now) > timedelta(days=1)):
                observation["may_be_superseded"] = True
            item["observation"] = observation
    for item in found:
        item.pop("_assignee", None)
        item.pop("_strength", None)
    open_rows = [item for item in found if item["status_category"] == "open"]
    history = [item for item in found if item["status_category"] == "done"]
    cancelled = [item for item in found if item["status_category"] == "cancelled"]
    truncated = (len(open_rows) > limit or len(history) > limit
                 or any(len(rows) >= candidate_limit for rows in rows_by_group.values()))
    status = "success" if not errors else ("partial" if any(rows_by_group.values()) or len(errors) < len(groups) else errors[0]["status"])
    return {"status": status, "tickets": open_rows[:limit], "history": history[:limit], "cancelled": cancelled[:limit],
            "matched_count": len(found), "checked_candidates": checked, "comments_fetched": fetched,
            "truncated": truncated, "identifiers_used": list(reference), "identifier_conflicts": conflicts,
            "mode": "+".join(sorted(modes)) or "none", "scope": scope, "errors": errors,
            "retrieved_at": now.isoformat(timespec="seconds"),
            "elapsed_ms": round((monotonic() - started) * 1000),
            "reason": "Accessible tickets checked against exact references; a shared reference does not prove a common "
                      "cause, a dependency or a confirmed fix. No match means no accessible match in this scope."}
