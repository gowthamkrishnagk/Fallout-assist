"""Uploaded document/SOP evidence, retained in the application database."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import uuid
import zipfile
from urllib.parse import urlsplit
from xml.etree import ElementTree

from .leases import HeldLease
from . import storage, okf, sop_bundle, sop_conversion
from .history import HistoryIndex, field, parse_failure
from .quality import source_quality

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 200_000
CHUNK_SIZE = 6000
FORMATS = {".txt": "text/plain", ".md": "text/markdown", ".pdf": "application/pdf",
           ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}


class IndexBusy(ValueError):
    pass


def extract_text(filename: str, content: bytes) -> tuple[str, str]:
    extension = "." + filename.rsplit(".", 1)[-1].lower()
    if extension not in FORMATS:
        raise ValueError("Choose a PDF, DOCX, TXT or Markdown file.")
    if not content or len(content) > MAX_FILE_BYTES:
        raise ValueError("Choose a non-empty file no larger than 10 MB.")
    try:
        if extension in {".txt", ".md"}:
            text = content.decode("utf-8-sig")
        elif extension == ".docx":
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                info = archive.getinfo("word/document.xml")
                if info.file_size > 4 * MAX_FILE_BYTES:
                    raise ValueError("The Word document contains too much expanded text.")
                raw = archive.read(info)
            if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
                raise ValueError("This Word XML format is not supported.")
            root = ElementTree.fromstring(raw)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            parts = []
            body = root.find("w:body", ns)
            if body is None:
                raise ValueError("The Word document has no readable body.")
            for node in body:
                if node.tag.endswith("}p"):
                    parts.append("".join(node.itertext()))
                elif node.tag.endswith("}tbl"):
                    for row in node.findall("w:tr", ns):
                        cells = [" ".join("".join(p.itertext()) for p in cell.findall(".//w:p", ns))
                                 for cell in row.findall("w:tc", ns)]
                        parts.append("|" + "|".join(cells) + "|")
            text = "\n".join(parts)
        else:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted:
                raise ValueError("Upload an unencrypted PDF.")
            if len(reader.pages) > 100:
                raise ValueError("PDFs are limited to 100 pages.")
            parts = []
            for page in reader.pages:
                stream = page.get_contents()
                if stream is not None and len(stream.get_data()) > 20 * MAX_FILE_BYTES:
                    raise ValueError("This PDF page is too complex to extract reliably.")
                parts.append(page.extract_text() or "")
                if sum(map(len, parts)) > MAX_TEXT_CHARS:
                    raise ValueError("Extracted text must be no longer than 200,000 characters.")
            text = "\n\n".join(parts)
    except (UnicodeDecodeError, zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise ValueError("The file could not be read. Text files must use UTF-8.") from exc
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError("The file could not be parsed. Upload a valid, unencrypted document.") from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if "\x00" in text or len(text) < 20:
        raise ValueError("No usable text found. Scanned PDFs need a text layer before upload.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError("Extracted text must be no longer than 200,000 characters.")
    return text, FORMATS[extension]


def document(document_id: str, include_file: bool = False) -> dict | None:
    with storage.connect() as db:
        columns = "*" if include_file else "id,title,kind,filename,media_type,text_content,context_json,byte_size,chunk_count,searchable_chunks,status,uploaded_by,created_at"
        row = db.execute(f"SELECT {columns} FROM uploaded_documents WHERE id=?", (document_id,)).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["context"] = json.loads(result.pop("context_json"))
    _knowledge_status(result, result["context"])
    return result


def _knowledge_status(item: dict, context: dict) -> None:
    metadata = context.get("okf")
    item["knowledge_format"] = "okf" if metadata is not None else "plain"
    if metadata is not None:
        reasons = okf.ineligibility(metadata)
        item.update(okf_status=metadata.get("status", "stable"),
                    okf_version=metadata.get("version", ""),
                    okf_eligible=not reasons, okf_reasons=reasons)
    bundle = context.get("knowledge_bundle")
    if bundle:
        item.update(bundle_path=bundle["path"], bundle_status=bundle["status"])
        conversion = (metadata or {}).get("conversion")
        notes = conversion.get("notes", []) if isinstance(conversion, dict) else []
        item["conversion_notes"] = [note for note in notes if isinstance(note, str)] if isinstance(notes, list) else []


def list_documents() -> list[dict]:
    with storage.connect() as db:
        items = [dict(row) for row in db.execute(
            "SELECT id,title,kind,filename,byte_size,chunk_count,searchable_chunks,status,uploaded_by,created_at,context_json "
            "FROM uploaded_documents ORDER BY created_at DESC")]
    for item in items:
        _knowledge_status(item, json.loads(item.pop("context_json")))
    return items


def _chunks(text: str) -> list[str]:
    chunks = []
    while text:
        boundary = min(len(text), CHUNK_SIZE)
        if boundary < len(text):
            split = text.rfind("\n", CHUNK_SIZE // 2, boundary)
            if split < 0:
                split = text.rfind(" ", CHUNK_SIZE // 2, boundary)
            if split >= 0:
                boundary = split
        chunks.append(text[:boundary].strip())
        text = text[boundary:].lstrip()
    return chunks


def _source_items(item: dict) -> list[dict]:
    chunks = _chunks(item["text_content"])
    result = []
    for number, body in enumerate(chunks, 1):
        metadata = {**{key: value for key, value in item["context"].items() if key != "knowledge_bundle"},
                    "document_id": item["id"], "filename": item["filename"],
                    "kind": item["kind"], "chunk_number": number, "chunk_count": len(chunks)}
        result.append({"source_key": f"DOC:{item['id']}:{number}", "source_type": "doc",
                       "issue_updated": item["created_at"], "summary": item["title"],
                       "step": metadata.get("step", ""), "error": metadata.get("error", ""),
                       "body": body, "url": f"/api/documents/{item['id']}/file",
                       "order_reason": metadata.get("order_reason", ""), "metadata": metadata,
                       "content_hash": hashlib.sha256(storage._json(
                           {"body": body, "title": item["title"], "metadata": metadata}).encode()).hexdigest()})
    return result


def _audit_details(item: dict, **extra) -> dict:
    return {"kind": item["kind"], "title": item["title"],
            "bundle_path": item.get("bundle_path", ""), **extra}


def _write_bundle(item: dict) -> dict:
    if not item.get("bundle_path"):
        return item
    original = document(item["id"], include_file=True)
    markdown = okf.render(item["context"]["okf"], item["text_content"])
    sop_bundle.write_procedure(item, markdown, base64.b64decode(original["file_base64"]))
    item["context"]["knowledge_bundle"]["status"] = "ready"
    with storage.connect() as db:
        db.execute("UPDATE uploaded_documents SET context_json=? WHERE id=?",
                   (storage._json(item["context"]), item["id"]))
    return document(item["id"])


def _index(item: dict, actor: str, index: HistoryIndex) -> dict:
    items = _source_items(item)
    keys = [source["source_key"] for source in items]
    usable = []
    assessed = []
    for source in items:
        meta = {**source["metadata"], "step": source["step"], "error": source["error"]}
        tier, reasons = source_quality("doc", meta, source["body"])
        assessed.append((source, tier, reasons))
        if tier != "low":
            usable.append(source)
    try:
        item = _write_bundle(item)
        blocked = [source["source_key"] for source, tier, _ in assessed
                   if tier == "low" and storage.source_document(source["source_key"])]
        if blocked:
            index.delete_many(blocked)
        if usable:
            index.upsert_many(usable)
        for source, tier, reasons in assessed:
            storage.upsert_document(source, tier, reasons)
        with storage.connect() as db:
            db.execute("UPDATE uploaded_documents SET status='ready',chunk_count=?,searchable_chunks=? WHERE id=?",
                       (len(items), len(usable), item["id"]))
        storage.set_state("corpus_version", storage.utc_now())
        storage.audit(actor, "document_indexed", item["id"],
                      _audit_details(item, chunks=len(items), searchable=len(usable)))
        if item.get("bundle_path"):
            sop_bundle.sync_catalog(list_documents())
    except Exception as exc:
        for key in keys:
            storage.remove_document(key)
        try:
            index.delete_many(keys)
        except Exception:
            pass  # Orphan vectors cannot be retrieved without their source rows.
        with storage.connect() as db:
            db.execute("UPDATE uploaded_documents SET status='failed',chunk_count=0,searchable_chunks=0 WHERE id=?", (item["id"],))
        if item.get("bundle_path") and isinstance(exc, (OSError, ValueError)):
            item["context"]["knowledge_bundle"]["status"] = "failed"
            with storage.connect() as db:
                db.execute("UPDATE uploaded_documents SET context_json=? WHERE id=?",
                           (storage._json(item["context"]), item["id"]))
        storage.audit(actor, "document_index_failed", item["id"], _audit_details(item, error_type=type(exc).__name__))
        if item.get("bundle_path"):
            try:
                sop_bundle.sync_catalog(list_documents())
            except (OSError, ValueError):
                pass  # Original and converted text remain in the database for retry.
    return document(item["id"])


def _form_metadata(value: dict | None) -> dict:
    if value is None:
        return {}
    allowed = {"type", "status", "version", "tags", "description", "source_url", "stale_after",
               "account_type", "billing_type", "target_system", "source_table_status"}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError("Upload metadata contains unsupported fields.")
    result = {key: item for key, item in value.items() if item != ""}
    source = result.pop("source_url", None)
    okf.validate({"type": "Playbook", **result})
    if source is not None:
        if not isinstance(source, str) or len(source) > 2048 or any(ord(char) < 32 for char in source):
            raise ValueError("Source URL must be a valid HTTP(S) URL up to 2048 characters.")
        parsed = urlsplit(source)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("Source URL must be HTTP(S) without embedded credentials.")
        result["source_url"] = source
    return result


def add_document(filename: str, content: bytes, title: str, kind: str,
                 context: dict, actor: str, metadata: dict | None = None) -> dict:
    filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if len(filename) > 200 or not filename or any(ord(char) < 32 for char in filename):
        raise ValueError("Use a filename with 1–200 printable characters.")
    if kind not in {"document", "sop"}:
        raise ValueError("Choose Document or SOP.")
    selected_metadata = _form_metadata(metadata)
    if selected_metadata and kind != "sop":
        raise ValueError("The metadata form applies to SOP uploads. Choose SOP or leave it blank.")
    title = (title or "").strip()
    if len(title) > 200 or any(not isinstance(value, str) or len(value) > 500 for value in context.values()):
        raise ValueError("Title is limited to 200 characters; context fields to 500.")
    text, media_type = extract_text(filename, content)
    text, knowledge = okf.parse(filename, text)
    title = title or (knowledge or {}).get("title") or filename
    identifier = uuid.uuid4().hex
    created_at = storage.utc_now()
    bundle_path = reference = ""
    conversion = None
    if kind == "sop":
        bundle_path, reference = sop_bundle.paths(identifier, title, filename)
        if knowledge is None:
            text, conversion = sop_conversion.to_markdown(filename, content, text)
            if len(text) < 20 or len(text) > MAX_TEXT_CHARS:
                raise ValueError("Converted SOP text must contain 20 to 200,000 characters.")
    declared = okf.context_values(knowledge) if knowledge is not None else {}
    for key, value in declared.items():
        if value and context.get(key) and context[key].strip().casefold() != value.strip().casefold():
            raise ValueError(f"Upload {key} conflicts with OKF metadata. Update the file or leave the field blank.")
    step, error = parse_failure(text)
    context = {"step": declared.get("step") or context.get("step") or step,
               "error": declared.get("error") or context.get("error") or error,
               "order_type": declared.get("order_type") or context.get("order_type") or field(text, "Order Type", "Order Type Failed"),
               "order_reason": declared.get("order_reason") or context.get("order_reason") or field(text, "Order Reason"),
               "release": declared.get("release") or context.get("release") or field(text, "Release")}
    if knowledge is not None:
        context["okf"] = knowledge
    if kind == "sop":
        if knowledge is None:
            knowledge = {"type": "Playbook", "title": title, "status": "stable", "version": "1",
                         "sources": [{"id": "original-document", "resource": "/" + reference}],
                         "generated": {"by": "falloutassist-converter/1", "at": created_at},
                         "conversion": conversion}
            for name, target in (("step", "failed_step"), ("error", "error_description"),
                                 ("order_type", "order_type"), ("order_reason", "order_reason"),
                                 ("release", "applicable_release")):
                if context.get(name):
                    knowledge[target] = context[name]
        source_url = selected_metadata.pop("source_url", None)
        knowledge.update(selected_metadata)
        if source_url and not any(source.get("resource") == source_url for source in knowledge.get("sources", [])):
            source_id = "upload-source-" + hashlib.sha256(source_url.encode()).hexdigest()[:12]
            knowledge["sources"] = [*knowledge.get("sources", []), {"id": source_id, "resource": source_url}]
        knowledge = okf.parse("procedure.md", okf.render(knowledge, text))[1]
        context["okf"] = knowledge
        context["knowledge_bundle"] = {"path": bundle_path, "status": "pending"}
        for name in ("account_type", "billing_type", "target_system"):
            value = knowledge.get(name)
            if value is not None and (not isinstance(value, str) or len(value) > 100):
                raise ValueError(f"SOP {name} must be a string up to 100 characters")
            if value:
                context[name] = value
    lease = HeldLease("jira_ingest")
    if not lease.acquire():
        raise IndexBusy("A history update is running. Try the upload again when it finishes.")
    try:
        with lease.fenced():  # every write re-checks lease ownership
            with storage.connect() as db:
                db.execute("INSERT INTO uploaded_documents "
                           "(id,title,kind,filename,media_type,file_base64,text_content,context_json,byte_size,status,uploaded_by,created_at) "
                           "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                           (identifier, title, kind, filename, media_type, base64.b64encode(content).decode(),
                            text, storage._json(context), len(content), "indexing", actor, created_at))
            storage.audit(actor, "document_uploaded", identifier,
                          {"kind": kind, "filename": filename, "title": title, "bundle_path": bundle_path})
            return _index(document(identifier), actor, HistoryIndex())
    finally:
        lease.release()


def retry_index(document_id: str, actor: str) -> dict | None:
    item = document(document_id)
    if item is None:
        return None
    lease = HeldLease("jira_ingest")
    if not lease.acquire():
        raise IndexBusy("A history update is running. Try again when it finishes.")
    try:
        with lease.fenced():  # every write re-checks lease ownership
            return _index(item, actor, HistoryIndex())
    finally:
        lease.release()


def delete_document(document_id: str, actor: str) -> bool:
    item = document(document_id)
    if item is None:
        return False
    lease = HeldLease("jira_ingest")
    if not lease.acquire():
        raise IndexBusy("A history update is running. Try again when it finishes.")
    try:
        with lease.fenced():  # every write re-checks lease ownership
            if item.get("bundle_path"):
                try:
                    sop_bundle.remove_procedure(item)
                except OSError as exc:
                    raise ValueError("Could not remove the SOP knowledge files. Check storage access and retry.") from exc
            keys = [source["source_key"] for source in _source_items(item)]
            for key in keys:
                storage.remove_document(key)
            with storage.connect() as db:
                db.execute("DELETE FROM uploaded_documents WHERE id=?", (document_id,))
            try:
                HistoryIndex().delete_many(keys)
            except Exception as exc:
                storage.audit(actor, "document_vector_cleanup_failed", document_id, {"error_type": type(exc).__name__})
            storage.set_state("corpus_version", storage.utc_now())
            storage.audit(actor, "document_deleted", document_id, _audit_details(item))
            if item.get("bundle_path"):
                try:
                    sop_bundle.sync_catalog(list_documents())
                except (OSError, ValueError):
                    storage.audit(actor, "knowledge_catalog_refresh_failed", document_id, {})
            return True
    finally:
        lease.release()


def restore_document_index(index: HistoryIndex) -> None:
    """A Jira rebuild must retain uploaded references in the shared vector index."""
    for item in list_documents():
        if item["status"] == "ready":
            rows = [source for source in _source_items(document(item["id"]))
                    if storage.source_tier("doc", source["source_key"]) != "low"
                    and not okf.ineligibility(source["metadata"].get("okf"))]
            if rows:
                index.upsert_many(rows)


def export_okf(item: dict, original_url: str) -> str:
    """Export source text and context; never invent review or verification events."""
    context = item["context"]
    metadata = dict(context.get("okf") or {
        "type": "Playbook" if item["kind"] == "sop" else "Reference",
        "title": item["title"], "status": "draft", "version": "1",
        "sources": [{"id": "original-document", "resource": original_url}],
    })
    for source, target in (("step", "failed_step"), ("error", "error_description"),
                           ("order_type", "order_type"), ("order_reason", "order_reason"),
                           ("release", "applicable_release")):
        aliases = {"step": ("step", "failed_step"), "error": ("error", "error_description"),
                   "release": ("release", "applicable_release")}.get(source, (target,))
        if context.get(source) and not any(metadata.get(alias) for alias in aliases):
            metadata[target] = context[source]
    return okf.render(metadata, item["text_content"])
