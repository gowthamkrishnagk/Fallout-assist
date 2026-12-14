"""A bounded OKF Markdown profile; no Google runtime or remote source fetching."""
from __future__ import annotations

from datetime import date, datetime, timezone
import math
from pathlib import PurePosixPath
import re

import yaml

MAX_FRONTMATTER = 16_384


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ValueError("OKF metadata keys must be unique strings.")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _json_value(value, depth=0):
    if depth > 10:
        raise ValueError("OKF metadata is nested too deeply.")
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, list):
        return [_json_value(item, depth + 1) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _json_value(item, depth + 1) for key, item in value.items()}
    raise ValueError("OKF metadata must contain JSON-compatible values.")


def timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError()
        return parsed
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("OKF timestamps must be ISO 8601 datetimes with a timezone.") from exc


def _string(meta: dict, name: str, limit: int, required=False):
    value = meta.get(name)
    if value is None and not required:
        return
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"OKF {name} must be a non-empty string up to {limit} characters.")


def validate(meta: dict) -> dict:
    _string(meta, "type", 120, True)
    for key, limit in (("title", 200), ("description", 2000)):
        _string(meta, key, limit)
    if not isinstance(meta.get("status", "stable"), str) or meta.get("status", "stable") not in {"draft", "stable", "deprecated"}:
        raise ValueError("OKF status must be draft, stable or deprecated.")
    if "stale_after" in meta:
        timestamp(meta["stale_after"])
    if "tags" in meta and (not isinstance(meta["tags"], list) or len(meta["tags"]) > 50
                           or any(not isinstance(tag, str) or len(tag) > 100 for tag in meta["tags"])):
        raise ValueError("OKF tags must be a list of up to 50 short strings.")
    sources = meta.get("sources", [])
    if not isinstance(sources, list) or len(sources) > 50:
        raise ValueError("OKF sources must be a list of up to 50 entries.")
    ids = set()
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Each OKF source must be a mapping with a resource.")
        _string(source, "resource", 2048, True)
        if "id" in source:
            _string(source, "id", 120, True)
            if source["id"] in ids:
                raise ValueError("OKF source IDs must be unique.")
            ids.add(source["id"])
    if "generated" in meta:
        if not isinstance(meta["generated"], dict):
            raise ValueError("OKF generated must be a mapping.")
        _string(meta["generated"], "by", 200, True)
        if "at" in meta["generated"]:
            timestamp(meta["generated"]["at"])
    if "verified" in meta:
        events = meta["verified"]
        events = [events] if isinstance(events, dict) else events
        if not isinstance(events, list) or len(events) > 50:
            raise ValueError("OKF verified must contain up to 50 verification events.")
        for event in events:
            if not isinstance(event, dict):
                raise ValueError("Each OKF verification event must be a mapping.")
            _string(event, "by", 200, True)
            timestamp(event.get("at"))
        meta["verified"] = events
    for name in ("failed_step", "step", "error", "error_description", "error_code",
                 "order_type", "order_reason", "applicable_release", "release"):
        if name in meta:
            # Numeric error codes are common YAML scalars; retain their textual identity.
            if name == "error_code" and isinstance(meta[name], int) and not isinstance(meta[name], bool):
                meta[name] = str(meta[name])
            _string(meta, name, 500)
    if "version" in meta:
        if isinstance(meta["version"], (int, float)) and not isinstance(meta["version"], bool):
            meta["version"] = str(meta["version"])
        _string(meta, "version", 100)
    return meta


def parse(filename: str, text: str) -> tuple[str, dict | None]:
    if not filename.lower().endswith(".md") or not text.startswith("---\n"):
        return text, None
    end = re.search(r"(?m)^---[ \t]*$", text[4:])
    if end is None:
        if re.search(r"(?m)^type\s*:", text):
            raise ValueError("OKF frontmatter needs a closing --- delimiter.")
        return text, None
    header = text[4:4 + end.start()]
    if len(header) > MAX_FRONTMATTER:
        raise ValueError("Markdown frontmatter is limited to 16 KB.")
    try:
        events = list(yaml.parse(header, Loader=_Loader))
        if len(events) > 2000 or any(isinstance(event, yaml.AliasEvent) for event in events):
            raise ValueError("OKF metadata aliases and oversized structures are not supported.")
        depth = 0
        for event in events:
            if isinstance(event, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
                depth += 1
                if depth > 10:
                    raise ValueError("OKF metadata is nested too deeply.")
            elif isinstance(event, (yaml.MappingEndEvent, yaml.SequenceEndEvent)):
                depth -= 1
        meta = yaml.load(header, Loader=_Loader)
    except yaml.YAMLError as exc:
        raise ValueError("Markdown frontmatter contains invalid or unsafe YAML.") from exc
    if not isinstance(meta, dict) or "type" not in meta:
        return text, None  # Preserve ordinary Markdown and unrelated frontmatter.
    if PurePosixPath(filename).name.lower() in {"index.md", "log.md"}:
        raise ValueError("OKF index.md and log.md are navigation files, not procedure evidence.")
    meta = validate(_json_value(meta))
    body = text[4 + end.end():].strip()
    if len(body) < 20:
        raise ValueError("OKF evidence needs at least 20 characters of Markdown body text.")
    return body, meta


def context_values(meta: dict) -> dict[str, str]:
    from .history import extract_error_code
    for first, second in (("failed_step", "step"), ("applicable_release", "release"), ("error", "error_description")):
        if meta.get(first) and meta.get(second) and meta[first].strip().casefold() != meta[second].strip().casefold():
            raise ValueError(f"OKF {first} conflicts with {second}.")
    error = meta.get("error") or meta.get("error_description") or ""
    code = meta.get("error_code") or ""
    found = extract_error_code(error)
    if code and found and found != code.upper():
        raise ValueError("OKF error_code conflicts with its error description.")
    if code and not found:
        error = f"{code} | {error}" if error else code
    if len(error) > 500:
        raise ValueError("The combined OKF error code and description is limited to 500 characters.")
    return {"step": meta.get("failed_step") or meta.get("step") or "", "error": error,
            "order_type": meta.get("order_type") or "", "order_reason": meta.get("order_reason") or "",
            "release": meta.get("applicable_release") or meta.get("release") or ""}


def ineligibility(meta: dict | None, now: datetime | None = None) -> list[str]:
    if meta is None:
        return []
    if not isinstance(meta, dict):
        return ["Invalid OKF metadata"]
    status = meta.get("status", "stable")
    if status != "stable":
        return [f"OKF {status} document is retained for reference only"]
    if meta.get("stale_after"):
        try:
            if timestamp(meta["stale_after"]) <= (now or datetime.now(timezone.utc)):
                return ["OKF document has passed stale_after and needs review"]
        except ValueError:
            return ["Invalid OKF freshness timestamp"]
    return []


def render(meta: dict, body: str) -> str:
    return "---\n" + yaml.safe_dump(meta, allow_unicode=True, sort_keys=False).strip() + "\n---\n\n" + body.strip() + "\n"
