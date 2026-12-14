"""Managed OKF files; the database remains authoritative and writes use the ingest lease."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
import re
import tempfile

from . import storage
from .config import DATA_DIR


def root() -> Path:
    return Path(os.getenv("OKF_BUNDLE_DIR") or DATA_DIR / "knowledge").expanduser().resolve()


def paths(identifier: str, title: str, filename: str) -> tuple[str, str]:
    if not re.fullmatch(r"[a-f0-9]{32}", identifier):
        raise ValueError("Invalid SOP document identifier.")
    slug = re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")[:60] or "procedure"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt", ".md"}:
        raise ValueError("Unsupported SOP source format.")
    return f"procedures/{slug}-{identifier}.md", f"references/{identifier}{suffix}"


def _target(relative: str) -> Path:
    base = root().resolve()
    target = (base / relative).resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError("Knowledge file must stay inside the configured bundle directory.")
    return target


def _write(relative: str, content: bytes) -> None:
    target = _target(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".okf-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_procedure(item: dict, markdown: str, original: bytes) -> None:
    path, reference = paths(item["id"], item["title"], item["filename"])
    _write(reference, original)
    _write(path, markdown.encode("utf-8"))


def remove_procedure(item: dict) -> None:
    for relative in paths(item["id"], item["title"], item["filename"]):
        _target(relative).unlink(missing_ok=True)


def _label(value: str) -> str:
    return re.sub(r"([\\\[\]*_`])", r"\\\1", html.escape(" ".join(value.split())))


def sync_catalog(items: list[dict]) -> None:
    entries = [item for item in items if item.get("bundle_path")]
    lines = ["# Procedures", "", "Managed by Fallout Assist. Search eligibility follows the application's evidence checks.", ""]
    for item in sorted(entries, key=lambda value: (value["title"].casefold(), value["id"])):
        filename = Path(item["bundle_path"]).name
        state = item.get("okf_status", "stable")
        count = item.get("searchable_chunks", 0)
        lines.append(f"- [{_label(item['title'])}]({filename}) - {state}; "
                     f"{item['status']}; {count} searchable passages.")
    _write("procedures/index.md", ("\n".join(lines) + "\n").encode("utf-8"))
    _write("index.md", ("---\nokf_version: '0.2'\n---\n\n# Fallout Assist knowledge\n\n"
                        "- [Procedures](procedures/index.md) - Uploaded SOPs and their search status.\n"
                        "- [Update log](log.md) - Upload, indexing and removal history.\n").encode("utf-8"))
    lines = ["# Knowledge update log", ""]
    day = None
    names = {"document_uploaded": "Creation", "document_indexed": "Indexing",
             "document_index_failed": "Indexing failed", "document_deleted": "Removal"}
    with storage.connect() as db:
        events = db.execute("SELECT created_at,action,subject,data_json FROM audit_events WHERE action IN "
                            "('document_uploaded','document_indexed','document_index_failed','document_deleted') "
                            "ORDER BY created_at DESC,id DESC")
        for event in events:
            data = json.loads(event["data_json"])
            if not data.get("bundle_path"):
                continue
            if event["created_at"][:10] != day:
                day = event["created_at"][:10]
                lines.extend([f"## {day}", ""])
            title = _label(data.get("title") or event["subject"])
            lines.append(f"- **{names[event['action']]}**: {title} ({event['subject']}); "
                         f"{event['created_at']}.")
    _write("log.md", ("\n".join(lines) + "\n").encode("utf-8"))
