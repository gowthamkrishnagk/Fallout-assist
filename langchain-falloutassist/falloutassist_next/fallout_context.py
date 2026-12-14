"""Source-attributed Jira context shared by reporting and resolution retrieval."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

# v3: bullet/bold bot labels, embedded Nokia codes and the structured error signature.
VERSION = "fallout-context-v3-error-signature"
FIELDS = {"account_type": "customfield_10880", "billing_type": "customfield_10897",
          "reporting_area": "customfield_10861", "order_type": "customfield_17929",
          "order_reason": "customfield_17928", "step": "customfield_17930",
          "error": "customfield_17931", "release": "customfield_13808"}
LABELS = {"account_type": ("Account type", "Customer Segment"), "billing_type": ("Type of Payment", "Billing Type"),
          "reporting_area": ("Reporting Area",), "order_type": ("Order Type", "Order Fallout Type"),
          "order_reason": ("Order Reason",), "step": ("Failed Step", "Step", "Orch Item Name"),
          "error": ("Error Description", "Error"), "release": ("Business Release", "Release")}
UNKNOWN = {"", "unknown", "undefined", "n/a", "na", "none", "null"}


def text(value) -> str:
    """Retain ADF paragraphs, table cells and code boundaries rather than flattening them."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(text(node) for node in value)
    if isinstance(value, dict):
        if value.get("type") == "text":
            return value.get("text", "")
        if value.get("type") == "hardBreak":
            return "\n"
        content = text(value.get("content", []))
        kind = value.get("type")
        if kind in {"tableCell", "tableHeader"}:
            return content.strip() + " | "
        if kind in {"paragraph", "heading", "listItem", "tableRow", "codeBlock"}:
            return content + "\n"
        return content or str(value.get("text", ""))
    return ""


def _value(value):
    if isinstance(value, dict):
        value = value.get("value", value.get("name"))
    if value is None:
        return None
    value = str(value).strip()
    return None if value.casefold() in UNKNOWN else value[:2000]


def labelled(body: str, names) -> str | None:
    for name in names:
        # Do not consume the next field when this label has an empty value.
        for line in body.splitlines():
            # Jira renders bot fields as bold list items ("- *Field*: value") or {*}wiki{*} marks.
            line = re.sub(r"\{\*\}|\*{1,2}", "", line).strip()
            line = re.sub(r"^(?:[-•>#]+|\d+[.)])\s+", "", line)
            found = re.match(r"(?:\|\s*)?" + re.escape(name) + r"[ \t]*(?::|\|)[ \t]*(.*)$", line, re.I)
            if found:
                return _value(found[1].strip(" |"))
    return None


def _time(value):
    try:
        parsed = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
        return parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else None
    except ValueError:
        return None


def operational_error(issue: dict) -> dict | None:
    """Latest timestamped Salesforce observation for this exact orchestration item.

    Only the reporting SAC BOT account may override a populated field. The source
    event must follow ticket creation and any explicit error/step field change,
    and precede resolution. Plain human comments never replace ticket context.
    """
    fields = issue.get("fields") or {}
    reporter = fields.get("reporter") or {}
    if reporter.get("displayName", "").strip().casefold() != "sac bot" or not reporter.get("accountId"):
        return None
    step_ids = {label[5:] for label in fields.get("labels") or []
                if isinstance(label, str) and label.startswith("STEP_")}
    description_step = labelled(text(fields.get("description")), ("Order Step Id", "OrderStepId"))
    if description_step:
        step_ids.add(description_step)
    if len(step_ids) != 1:
        return None
    baseline = _time(fields.get("created"))
    if baseline is None:
        return None
    for event in (issue.get("changelog") or {}).get("histories") or []:
        if any(item.get("fieldId") in {FIELDS["error"], FIELDS["step"]} or
               str(item.get("field", "")).casefold() in {"order fallout error description", "order fallout step"}
               for item in event.get("items") or []):
            changed = _time(event.get("created"))
            if changed and changed > baseline:
                baseline = changed
    resolved = _time(fields.get("resolutiondate"))
    observations = []
    for comment in (fields.get("comment") or {}).get("comments") or []:
        if (comment.get("author") or {}).get("accountId") != reporter["accountId"]:
            continue
        body = text(comment.get("body"))
        if "update from salesforce" not in body.casefold() or "updated by the lcpr order fallout tickets bot" not in body.casefold():
            continue
        if labelled(body, ("OrderStepId", "Order Step Id")) not in step_ids:
            continue
        error = labelled(body, ("PR_Error_Description__c",))
        observed, posted = _time(labelled(body, ("LastModifiedDate",))), _time(comment.get("created"))
        if not error or not observed or not posted or observed <= baseline or observed > posted + timedelta(minutes=5):
            continue
        if resolved and (observed > resolved or posted > resolved):
            continue
        observations.append({"value": error, "comment_id": str(comment.get("id") or ""),
                             "observed_at": observed.isoformat(), "posted_at": posted.isoformat()})
    if not observations:
        return None
    latest = max(observations, key=lambda item: (item["observed_at"], item["posted_at"]))
    if len({item["value"] for item in observations if item["observed_at"] == latest["observed_at"]}) != 1:
        return None
    return latest


def extract(issue: dict) -> dict:
    fields = issue.get("fields") or {}
    body = text(fields.get("description"))
    values, origins, conflicts = {}, {}, []
    for name, field_id in FIELDS.items():
        raw = fields.get(field_id)
        direct, fallback = _value(raw), labelled(body, LABELS[name])
        values[name] = direct or fallback
        origins[name] = {"kind": "jira_field" if direct else "description" if fallback else "unknown",
                         "field_id": field_id, "raw_value": raw}
        if direct and fallback and direct.casefold() != fallback.casefold():
            conflicts.append({"field": name, "selected": direct, "alternative": fallback,
                              "alternative_source": "description"})
    if not values["step"]:
        found = re.search(r"(?i)Failed Step:[ \t]*(.+?)(?:[ \t]+-[ \t]*Order:|$)", fields.get("summary") or "")
        if found:
            values["step"] = found[1].strip()[:500]
            origins["step"] = {"kind": "summary"}
    if not values["error"]:
        for comment in reversed((fields.get("comment") or {}).get("comments") or []):
            if (comment.get("author") or {}).get("displayName", "").strip().casefold() != "sac bot":
                continue
            error = labelled(text(comment.get("body")), ("PR_Error_Description__c",))
            if error:
                values["error"] = error
                origins["error"] = {"kind": "comment", "comment_id": str(comment.get("id", ""))}
                break
    observation = operational_error(issue)
    if observation:
        previous = values["error"]
        values["error"] = observation["value"]
        origins["error"] = {"kind": "salesforce_update", "field_id": FIELDS["error"],
                             "raw_value": fields.get(FIELDS["error"]),
                             "comment_id": observation["comment_id"], "observed_at": observation["observed_at"]}
        if previous and previous.casefold() != observation["value"].casefold():
            conflicts.append({"field": "error", "selected": observation["value"], "alternative": previous,
                              "alternative_source": "jira_field_or_description",
                              "resolved_by": "later_same_step_salesforce_observation"})
    systems = [system for system in ("Aria", "Matrixx", "Nokia", "Asurion", "Emarsys", "BlueIQ")
               if re.search(r"\b" + system + r"\b", values.get("step") or "", re.I)]
    values["target_system"] = systems[0] if len(systems) == 1 else None
    origins["target_system"] = {"kind": "derived_from_step" if systems else "unknown"}
    from .signatures import error_signature
    signature = error_signature(values.get("error") or "")
    values["error_code"] = signature["primary_code"] or None
    origins["error_code"] = {"kind": "derived_from_error" if values["error_code"] else "unknown"}
    from .related_tickets import identifiers
    return {"schema_version": VERSION, "identifiers": identifiers(issue),
            # Provenance of these parts is origins["error"]; the original text is values["error"].
            "error_signature": {name: signature[name] for name in
                                ("version", "primary_code", "all_codes", "fault_code", "task", "normalized")},
            "reference_fix_versions": [version.get("name") for version in fields.get("fixVersions", []) if version.get("name")],
            "ticket_identity": {"key": issue.get("key"),
            "created": fields.get("created"), "status": (fields.get("status") or {}).get("name", "")},
            "values": values, "origins": origins, "conflicts": conflicts,
            "unknown_fields": [key for key, value in values.items() if value is None]}


def canonical_lines(context: dict) -> str:
    labels = {**{key: names[0] for key, names in LABELS.items()}, "target_system": "Target System", "error_code": "Error Code"}
    labels["release"] = "Release"
    return "\n".join(f"{labels[key]}: {value}" for key, value in context["values"].items() if value)


def normalize_signature(value: str) -> str:
    """Only explicit instance values are interchangeable; retain operation semantics."""
    value = value or ""
    value = re.sub(r"\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b", "<id>", value, flags=re.I)
    value = re.sub(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?", "<timestamp>", value)
    value = re.sub(r"(?i)\b(ExternalId|MSISDN|BAN-CAN|OrderId|OrderNumber|RequestId|CorrelationId|ICCID|IMSI)\s*[:=]\s*['\"]?[\w.-]+['\"]?", r"\1=<id>", value)
    return " ".join(value.casefold().split())


def context_conflicts(source: dict, current: dict) -> list[str]:
    reasons = []
    for name in ("account_type", "billing_type", "target_system"):
        actual, expected = _value(current.get(name)), _value(source.get(name))
        if actual and expected and actual.casefold() != expected.casefold():
            reasons.append(f"Incompatible {name.replace('_', ' ')}")
    return reasons


def timestamp(value: str) -> str:
    """Canonical RFC3339 timestamps; Jira offsets may omit the colon."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Jira timestamp must contain a timezone")
    return parsed.isoformat()
