"""One failure signature for ingestion, ranking and the evidence gate.

The signature keeps the parts of an error that change its meaning (primary code,
Nokia NE fault code, failed task, message) and removes only identified instance
values (phone numbers, record IDs, the processing node). Unlabelled numbers and
technical constants are kept.
"""

from __future__ import annotations

import re

SIGNATURE_VERSION = "error-signature-v1"


def extract_error_code(text: str) -> str:
    """Extract explicit short error codes without mistaking a leading year for one."""
    value = (text or "").strip()
    patterns = (
        r"^\s*\[?(-?\d{1,6})\]?\s*$",
        r"(?i)\b(?:error\s*code|status\s*code|http(?:\s+status)?)\s*[:=# ]+([A-Z][A-Z0-9_-]*|-?\d{1,6})\b",
        r"(?i)\berror\s*[:=#]\s*([A-Z][A-Z0-9_-]*|-?\d{1,6})\b",
        # Nokia wording: "rolled back due to error 36502- External error ...".
        r"(?i)\b(?:due\s+to\s+error\s+(\d{3,6})\b|error\s+(\d{3,6})\s*-\s)",
        r"^\s*\[?([A-Z][A-Z0-9_-]{1,30}|-?\d{1,6})\]?\s*(?:(?:\||:|-|–)|(?=\s+[A-Z]))",
        r"\b(UNABLE_TO_LOCK_ROW|DUPLICATE_VALUE|REQUEST_LIMIT_EXCEEDED)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, value)
        if match:
            code = next(group for group in match.groups() if group).upper()
            if re.match(r"^\d{4}$", code) and re.search(r"^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}", value):
                continue
            return code
    return ""


_FAULT = re.compile(r"(?i)\bNE\s+fault\s+code\s*[:=#]?\s*(\d{1,6})\b")
_TASK = re.compile(r"(?i)\bin\s+task\s+([A-Za-z][A-Za-z0-9_]{2,80})\b")
_CODES = re.compile(r"(?i)\b(?:due\s+to\s+)?error\s+(\d{3,6})\b")


def normalize_instances(value: str) -> str:
    """Replace identified per-ticket values; keep codes, constants and wording."""
    value = value or ""
    # Jira errors often carry these values without an equals sign, or inside
    # the quoted globalName clause used by Nokia's AddMsisdn task.
    value = re.sub(r"(?i)\b(globalname\s+having\s+value)\s*['\"]?[0-9]{6,}['\"]?", r"\1 instanceid", value)
    value = re.sub(
        r"(?i)\b(msisdn|accessnumber|iccid|imsi|ban(?:-can)?|"
        r"order(?:\s*(?:id|number))?|externalid|requestid|correlationid)"
        r"(\s*[:=]\s*|\s+)(['\"]?)(?=[a-z0-9_-]*\d)([a-z0-9][a-z0-9_-]{5,})(['\"]?)",
        r"\1 instanceid", value)
    # Nokia names the processing node that handled the request; any node can
    # return the same provisioning error.
    value = re.sub(r"(?i)\b(processed\s+by\s+pg\s+node)\s*:\s*[a-z0-9_-]+", r"\1 instanceid", value)
    # Phone numbers and Salesforce record IDs are per-ticket values wherever they
    # appear. Ten or more digits is a phone number; shorter numbers may be codes.
    value = re.sub(r"(?<![\w.-])\+?\d{10,}(?![\w.-])", " instanceid ", value)
    return re.sub(r"\b[A-Za-z0-9]{15}(?:[A-Za-z0-9]{3})?\b",
                  lambda m: " instanceid " if (sum(c.isdigit() for c in m.group()) >= 4
                                               and sum(c.isalpha() for c in m.group()) >= 2) else m.group(),
                  value)


def error_signature(text: str) -> dict:
    """Structured parts of one error text. Several distinct codes are all kept."""
    original = text or ""
    codes = list(dict.fromkeys(_CODES.findall(original)))
    return {"version": SIGNATURE_VERSION,
            "primary_code": extract_error_code(original),
            "all_codes": codes,
            "fault_code": (_FAULT.search(original) or [None, ""])[1],
            "task": (_TASK.search(original) or [None, ""])[1],
            "normalized": " ".join(normalize_instances(original).casefold().split()),
            "original": original}


def signature_conflicts(left: str, right: str) -> list[str]:
    """Explicit parts that differ. Unknown on either side is never a conflict."""
    a, b = error_signature(left), error_signature(right)
    reasons = []
    for name, label in (("primary_code", "error code"), ("fault_code", "NE fault code"), ("task", "failed task")):
        if a[name] and b[name] and a[name].casefold() != b[name].casefold():
            reasons.append(f"Different {label}: {a[name]} vs {b[name]}")
    return reasons
