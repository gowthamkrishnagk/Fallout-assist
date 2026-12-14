"""SOP conversion, filesystem bundle and actual upload/retry/remove integration."""
import base64
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from falloutassist_next import documents, okf, sop_bundle, storage

TEXT = b"Failed Step: Suspend insurance\nError: HTTP 409: account exists\nSolution applied: Update the enrollment ID in Salesforce; Retry the failed step."


def word_source():
    xml = '''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
      <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Preconditions</w:t></w:r></w:p>
      <w:p><w:r><w:t>Check the source account.</w:t></w:r></w:p>
      <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Workaround</w:t></w:r></w:p>
      <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Update the enrollment ID in Salesforce.</w:t></w:r></w:p>
      <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Retry the failed step.</w:t></w:r></w:p>
      <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Verify the result</w:t></w:r></w:p>
      <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Field</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Expected</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Enrollment</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Active</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
      </w:body></w:document>'''
    numbering = '''<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:abstractNum w:abstractNumId="0"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/></w:lvl></w:abstractNum>
      <w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>'''
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", xml)
        archive.writestr("word/numbering.xml", numbering)
    return buffer.getvalue()


class BundleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.bundle = self.base / "knowledge"
        connect = storage.connect
        for item in (patch.dict(os.environ, {"SESSION_SECRET": "isolated-sop-bundle-tests"}),
                     patch.object(storage, "database_backend", return_value="sqlite"),
                     patch.object(storage, "connect", side_effect=lambda: connect(self.base / "test.sqlite3")),
                     patch.object(sop_bundle, "root", return_value=self.bundle),
                     patch.object(documents, "HistoryIndex")):
            value = item.start()
            self.addCleanup(item.stop)
            if getattr(item, "attribute", None) == "HistoryIndex":
                self.index = value.return_value
        storage.initialize()

    def add(self, filename="no-subscriber.txt", content=TEXT, title="No subscriber exists", **extra):
        return documents.add_document(filename, content, title, "sop", extra, "tester")

    def test_sop_is_converted_logged_listed_and_indexed_with_its_original(self):
        item = self.add()
        self.assertEqual(item["knowledge_format"], "okf")
        self.assertEqual(item["bundle_status"], "ready")
        self.assertEqual(item["searchable_chunks"], 1)
        body, meta = okf.parse("sop.md", (self.bundle / item["bundle_path"]).read_text(encoding="utf-8"))
        self.assertEqual(body, TEXT.decode())
        self.assertEqual(meta["status"], "stable")
        self.assertNotIn("verified", meta)
        self.assertEqual(meta["generated"]["by"], "falloutassist-converter/1")
        reference = meta["sources"][0]["resource"].lstrip("/")
        self.assertEqual((self.bundle / reference).read_bytes(), TEXT)
        self.assertIn("procedures/index.md", (self.bundle / "index.md").read_text())
        listing = (self.bundle / "procedures/index.md").read_text()
        self.assertIn(Path(item["bundle_path"]).name, listing)
        self.assertIn("1 searchable passages", listing)
        log = (self.bundle / "log.md").read_text()
        self.assertIn("**Creation**", log)
        self.assertIn("**Indexing**", log)
        self.assertEqual(self.index.upsert_many.call_args.args[0][0]["body"], body)
        self.assertEqual(base64.b64decode(documents.document(item["id"], True)["file_base64"]), TEXT)

    def test_word_preserves_heading_action_order_numbering_and_tables(self):
        original = word_source()
        item = self.add("sop.docx", original, step="Suspend insurance", error="HTTP 409: account exists")
        body = item["text_content"]
        for text in ("# Preconditions", "# Workaround", "1. Update the enrollment ID", "2. Retry the failed step",
                     "# Verify the result", "|Field|Expected|", "|---|---|", "|Enrollment|Active|"):
            self.assertIn(text, body)
        self.assertLess(body.index("1. Update"), body.index("2. Retry"))
        self.assertEqual(item["searchable_chunks"], 1)
        self.assertEqual((self.bundle / f"references/{item['id']}.docx").read_bytes(), original)

    def test_pdf_sop_is_converted_and_records_layout_limit(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
        writer = PdfWriter()
        page = writer.add_blank_page(400, 400)
        content = DecodedStreamObject()
        content.set_data(b"BT /F1 12 Tf 10 100 Td (Update the enrollment ID in Salesforce) Tj ET")
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})})})
        page[NameObject("/Contents")] = content
        buffer = io.BytesIO()
        writer.write(buffer)
        item = self.add("sop.pdf", buffer.getvalue())
        self.assertEqual(item["knowledge_format"], "okf")
        self.assertIn("PDF text extraction", item["conversion_notes"][0])
        self.assertTrue((self.bundle / item["bundle_path"]).is_file())

    def test_same_titles_and_path_like_titles_do_not_overwrite_or_escape(self):
        first = self.add(title="../../No subscriber [exists]")
        second = self.add(title="../../No subscriber [exists]")
        self.assertNotEqual(first["bundle_path"], second["bundle_path"])
        for item in (first, second):
            path = (self.bundle / item["bundle_path"]).resolve()
            self.assertTrue(path.is_relative_to(self.bundle.resolve()))
            self.assertTrue(path.is_file())
        self.assertEqual((self.bundle / "log.md").read_text().count("**Creation**"), 2)
        with self.assertRaises(ValueError):
            sop_bundle._target("../outside.md")

    def test_supplied_draft_metadata_is_retained_and_not_vector_indexed(self):
        data = okf.render({"type": "Playbook", "status": "draft", "version": "3"}, TEXT.decode()).encode()
        item = self.add("draft.md", data)
        self.assertEqual(item["searchable_chunks"], 0)
        self.assertEqual(item["okf_status"], "draft")
        self.assertEqual(item["okf_version"], "3")
        self.assertTrue((self.bundle / item["bundle_path"]).is_file())
        self.assertIn("draft", (self.bundle / "procedures/index.md").read_text())
        self.index.upsert_many.assert_not_called()

    def test_vector_failure_and_retry_reuse_one_procedure_and_creation_entry(self):
        self.index.upsert_many.side_effect = RuntimeError("index unavailable")
        item = self.add()
        self.assertEqual(item["status"], "failed")
        self.assertTrue((self.bundle / item["bundle_path"]).is_file())
        self.assertEqual(storage.all_document_keys("doc"), [])
        self.index.upsert_many.side_effect = None
        retried = documents.retry_index(item["id"], "tester")
        self.assertEqual(retried["status"], "ready")
        self.assertEqual(retried["bundle_path"], item["bundle_path"])
        self.assertEqual(len(list((self.bundle / "procedures").glob("*.md"))), 2)
        log = (self.bundle / "log.md").read_text()
        self.assertEqual(log.count("**Creation**"), 1)
        self.assertIn("**Indexing failed**", log)

    def test_bundle_disk_failure_retains_original_and_retry_repairs_files(self):
        with patch.object(sop_bundle, "_write", side_effect=OSError("disk unavailable")):
            item = self.add()
        self.assertEqual(item["status"], "failed")
        self.assertEqual(item["bundle_status"], "failed")
        self.assertEqual(item["searchable_chunks"], 0)
        self.assertEqual(storage.all_document_keys("doc"), [])
        self.index.upsert_many.assert_not_called()
        item = documents.retry_index(item["id"], "tester")
        self.assertEqual(item["status"], "ready")
        self.assertEqual(item["bundle_status"], "ready")
        self.assertTrue((self.bundle / "log.md").exists())

    def test_catalog_failure_does_not_leave_partial_searchable_sources(self):
        with patch.object(sop_bundle, "sync_catalog", side_effect=OSError("catalog unavailable")):
            item = self.add()
        self.assertEqual(item["status"], "failed")
        self.assertEqual(storage.all_document_keys("doc"), [])
        self.assertEqual(documents.retry_index(item["id"], "tester")["status"], "ready")

    def test_remove_deletes_procedure_and_original_and_updates_log_and_listing(self):
        item = self.add()
        documents.delete_document(item["id"], "tester")
        self.assertFalse((self.bundle / item["bundle_path"]).exists())
        self.assertFalse((self.bundle / f"references/{item['id']}.txt").exists())
        self.assertNotIn(Path(item["bundle_path"]).name, (self.bundle / "procedures/index.md").read_text())
        self.assertIn("**Removal**", (self.bundle / "log.md").read_text())
        self.assertEqual(storage.all_document_keys("doc"), [])

    def test_reference_document_does_not_create_sop_files(self):
        item = documents.add_document("ref.txt", TEXT, "Reference", "document", {}, "tester")
        self.assertEqual(item["knowledge_format"], "plain")
        self.assertFalse(self.bundle.exists())

    def test_manual_metadata_is_saved_in_yaml_and_controls_search_eligibility(self):
        selected = {"type": "Playbook", "status": "draft", "version": "4", "tags": ["aria", "subscriber"],
                    "description": "Support-reviewed scope to be completed", "source_url": "https://wiki.example/sop/42"}
        item = documents.add_document("sop.docx", word_source(), "Subscriber recovery", "sop",
                                      {"step": "Suspend insurance", "error": "HTTP 409: account exists"}, "tester", metadata=selected)
        _, meta = okf.parse("sop.md", (self.bundle / item["bundle_path"]).read_text(encoding="utf-8"))
        for key in ("type", "status", "version", "tags", "description"):
            self.assertEqual(meta[key], selected[key])
        self.assertIn("https://wiki.example/sop/42", [source["resource"] for source in meta["sources"]])
        self.assertTrue(any(source["resource"].startswith("/references/") for source in meta["sources"]))
        self.assertEqual(meta["failed_step"], "Suspend insurance")
        self.assertNotIn("verified", meta)
        self.assertEqual(item["searchable_chunks"], 0)
        self.index.upsert_many.assert_not_called()

    def test_selected_values_override_only_selected_okf_fields(self):
        meta = {"type": "Playbook", "status": "draft", "version": "7", "tags": ["existing"],
                "custom_owner": "Operations"}
        data = okf.render(meta, TEXT.decode()).encode()
        item = documents.add_document("sop.md", data, "Existing", "sop", {}, "tester", metadata={"status": "stable"})
        self.assertEqual(item["context"]["okf"], {**meta, "status": "stable"})
        self.assertGreater(item["searchable_chunks"], 0)

    def test_invalid_metadata_is_rejected_before_database_or_filesystem_writes(self):
        for selected in ({"status": "approved"}, {"tags": "aria"}, {"verified": {"by": "human:fake"}},
                         {"source_url": "javascript:alert(1)"}, {"source_url": "https://user:secret@example.com"},
                         {"type": "" , "version": "x" * 101}):
            with self.subTest(metadata=selected), self.assertRaises(ValueError):
                documents.add_document("sop.txt", TEXT, "Invalid", "sop", {}, "tester", metadata=selected)
        self.assertEqual(documents.list_documents(), [])
        self.assertFalse(self.bundle.exists())

    def test_upload_api_exposes_converted_markdown_and_navigation(self):
        from fastapi.testclient import TestClient
        from falloutassist_next import web
        web.app.dependency_overrides[web._admin] = lambda: {"email": "tester"}
        self.addCleanup(web.app.dependency_overrides.clear)
        with TestClient(web.app) as client:
            self.assertEqual(client.get("/api/documents/knowledge-files/index").status_code, 404)
            csrf = {"x-csrf-token": client.get("/api/session").json()["csrf"]}
            response = client.post("/api/documents", files={"file": ("sop.docx", word_source())},
                                   data={"kind": "sop", "title": "No subscriber exists",
                                         "metadata_json": json.dumps({"status": "draft", "version": "2", "tags": ["subscriber"]})}, headers=csrf)
            self.assertEqual(response.status_code, 200, response.text)
            item = response.json()
            self.assertEqual(item["bundle_status"], "ready")
            self.assertEqual(item["okf_status"], "draft")
            self.assertEqual(item["okf_version"], "2")
            self.assertEqual(item["searchable_chunks"], 0)
            self.assertIn("# Workaround", client.get(f"/api/documents/{item['id']}/okf").text)
            for name in ("index", "log", "procedures"):
                navigation = client.get("/api/documents/knowledge-files/" + name)
                self.assertEqual(navigation.status_code, 200)
                self.assertIn("text/markdown", navigation.headers["content-type"])
            self.assertEqual(client.get("/api/documents/knowledge-files/unknown").status_code, 422)
            for invalid in ("[1, 2]", "{bad JSON}", json.dumps({"tags": "not a list"})):
                rejected = client.post("/api/documents", files={"file": ("sop.txt", TEXT)},
                                       data={"kind": "sop", "metadata_json": invalid}, headers=csrf)
                self.assertEqual(rejected.status_code, 400, rejected.text)
            self.assertEqual(len(documents.list_documents()), 1)


if __name__ == "__main__":
    unittest.main()
