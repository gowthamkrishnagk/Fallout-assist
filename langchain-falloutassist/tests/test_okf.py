"""OKF metadata, document integration and evidence gates without external calls."""
import copy
import json
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from falloutassist_next import documents, okf, quality, storage, workflow, sop_bundle
from falloutassist_next.config import DEFAULTS
from falloutassist_next.history import HistoryIndex

STEP = "Suspend insurance"
ERROR = "HTTP 409: account exists"
ACTION = "Update the enrollment ID in Salesforce"
BODY = f"# Preconditions\nCheck the source account.\n\n# Workaround\n1. {ACTION}.\n2. Retry the failed step.\n\n# Verify the result\nConfirm the enrollment is active."
META = {"type": "Playbook", "title": "Enrollment recovery", "status": "stable", "version": "2",
        "failed_step": STEP, "error_description": ERROR,
        "sources": [{"id": "sop", "resource": "references/enrollment.pdf"}],
        "custom_extension": {"owner": "Operations", "priority": 2}}


def content(**changes):
    return okf.render({**copy.deepcopy(META), **changes}, BODY).encode()


class FormatTests(unittest.TestCase):
    def test_metadata_roundtrip_keeps_extensions_sources_and_body(self):
        body, meta = okf.parse("procedure.md", content().decode())
        self.assertEqual(body, BODY)
        self.assertEqual(meta, META)
        self.assertEqual(okf.parse("again.md", okf.render(meta, body)), (BODY, META))

    def test_plain_markdown_and_unrelated_frontmatter_are_unchanged(self):
        for text in (BODY, "---\ntitle: Ordinary Markdown\n---\n" + BODY):
            self.assertEqual(okf.parse("plain.md", text), (text, None))

    def test_type_only_is_valid_and_defaults_to_stable(self):
        body, meta = okf.parse("reference.md", okf.render({"type": "Reference"}, BODY))
        self.assertEqual(okf.ineligibility(meta), [])
        self.assertEqual(body, BODY)

    def test_bad_status_sources_yaml_aliases_duplicates_and_unsafe_tags_fail(self):
        cases = [content(status="approved").decode(), content(status=["stable"]).decode(),
                 content(sources=[{"id": "missing-resource"}]).decode(),
                 content(stale_after="2026-10-27").decode(),
                 "---\ntype: Playbook\ntype: Reference\n---\n" + BODY,
                 "---\ntype: Playbook\nx: &a [one]\ny: *a\n---\n" + BODY,
                 "---\ntype: !!python/object/apply:os.system ['echo bad']\n---\n" + BODY,
                 "---\ntype: Playbook\n" + BODY]
        for text in cases:
            with self.subTest(text=text[:70]), self.assertRaises(ValueError):
                okf.parse("procedure.md", text)

    def test_oversized_and_deep_frontmatter_are_bounded(self):
        with self.assertRaises(ValueError):
            okf.parse("sop.md", "---\ntype: Playbook\nlong: " + "x" * 17000 + "\n---\n" + BODY)
        with self.assertRaises(ValueError):
            okf.parse("sop.md", "---\ntype: Playbook\nx: " + "[" * 20 + "1" + "]" * 20 + "\n---\n" + BODY)

    def test_reserved_navigation_names_are_not_evidence_concepts(self):
        for name in ("index.md", "log.md"):
            with self.assertRaises(ValueError):
                okf.parse(name, content().decode())

    def test_numeric_codes_versions_and_verification_mapping_are_supported(self):
        meta = okf.parse("sop.md", content(error_code=409, version=3,
            verified={"by": "human:reviewer", "at": "2026-10-27T10:00:00Z"}).decode())[1]
        self.assertEqual(meta["version"], "3")
        self.assertEqual(meta["error_code"], "409")
        self.assertEqual(meta["verified"][0]["by"], "human:reviewer")

    def test_conflicting_failure_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            okf.context_values({**META, "error_code": "500"})
        with self.assertRaises(ValueError):
            okf.context_values({**META, "step": "Different step"})

    def test_expiration_boundary_and_lifecycle(self):
        now = datetime(2026, 10, 27, tzinfo=timezone.utc)
        self.assertTrue(okf.ineligibility({"status": "stable", "stale_after": now.isoformat()}, now))
        self.assertFalse(okf.ineligibility({"status": "stable", "stale_after": "2026-10-28T00:00:00Z"}, now))
        for status in ("draft", "deprecated"):
            self.assertTrue(okf.ineligibility({"status": status}, now))

    def test_markdown_action_section_excludes_other_sections(self):
        selected = quality.resolution_text(BODY)
        self.assertIn(ACTION, selected)
        self.assertNotIn("Preconditions", selected)
        self.assertNotIn("Confirm the enrollment", selected)
        self.assertEqual(quality.source_quality("doc", {"step": STEP, "error": ERROR}, BODY)[0], "high")

    def test_declared_human_verification_does_not_upgrade_weak_evidence(self):
        declared = {"type": "Playbook", "verified": [{"by": "human:reviewer", "at": "2026-10-27T00:00:00Z"}]}
        self.assertEqual(quality.source_quality("doc", {"okf": declared}, "Resolved and closed.")[0], "low")

    def test_draft_cannot_skip_a_markdown_prerequisite(self):
        candidate = {"key": "DOC:example:1", "comment": BODY}
        draft = {"steps": [{"text": ACTION, "source_key": candidate["key"], "source_excerpt": ACTION}]}
        self.assertTrue(quality.draft_support_reasons([candidate], draft))
        draft["steps"].insert(0, {"text": "Check the source account", "source_key": candidate["key"],
                                  "source_excerpt": "Check the source account."})
        self.assertEqual(quality.draft_support_reasons([candidate], draft), [])


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        connection = storage.connect
        path = Path(temporary.name) / "okf.sqlite3"
        for item in (patch.object(storage, "database_backend", return_value="sqlite"),
                     patch.object(storage, "connect", side_effect=lambda: connection(path)),
                     patch.object(sop_bundle, "root", return_value=Path(temporary.name) / "knowledge"),
                     patch.object(documents, "HistoryIndex")):
            value = item.start(); self.addCleanup(item.stop)
            if item.attribute == "HistoryIndex": self.index = value.return_value
        storage.initialize()

    def add(self, **metadata):
        return documents.add_document("procedure.md", content(**metadata), "", "sop", {}, "tester")

    def search(self, query):
        from langchain_core.documents import Document
        key = storage.all_document_keys("doc")[0]
        with patch("falloutassist_next.history._store") as vector, patch("falloutassist_next.history._embedding_window"):
            vector.return_value.similarity_search_with_score.return_value = [(Document(page_content="", metadata={"source_key": key}), .05)]
            return HistoryIndex().search(query, 5, .7, set())

    def test_upload_populates_context_preserves_original_and_indexes_body_only(self):
        item = self.add()
        self.assertEqual(item["title"], META["title"])
        self.assertEqual(item["knowledge_format"], "okf")
        self.assertEqual(item["context"]["step"], STEP)
        self.assertEqual(item["context"]["error"], ERROR)
        self.assertEqual(item["context"]["okf"], META)
        source = self.index.upsert_many.call_args.args[0][0]
        self.assertEqual(source["body"], BODY)
        self.assertEqual(source["metadata"]["okf"]["sources"], META["sources"])
        listing = documents.list_documents()[0]
        self.assertTrue(listing["okf_eligible"])
        self.assertEqual(listing["okf_version"], "2")

    def test_draft_deprecated_and_expired_documents_are_reference_only(self):
        for changes in ({"status": "draft"}, {"status": "deprecated"}, {"stale_after": "2000-01-01T00:00:00Z"}):
            item = self.add(**changes)
            self.assertEqual(item["status"], "ready")
            self.assertEqual(item["searchable_chunks"], 0)
            self.assertFalse(item["okf_eligible"])
        self.index.upsert_many.assert_not_called()
        for key in storage.all_document_keys("doc"):
            self.assertEqual(storage.source_tier("doc", key), "low")

    def test_expiry_after_indexing_is_rechecked_in_search_and_rebuild(self):
        self.add(stale_after="2099-01-01T00:00:00Z")
        self.assertEqual(len(self.search(f"Failed Step: {STEP}\nError: {ERROR}")["candidates"]), 1)
        check = okf.ineligibility
        with patch.object(okf, "ineligibility", side_effect=lambda meta: check(meta, datetime(2100, 1, 1, tzinfo=timezone.utc))):
            self.assertEqual(self.search(f"Failed Step: {STEP}\nError: {ERROR}")["candidates"], [])
            self.index.reset_mock()
            documents.restore_document_index(self.index)
            self.index.upsert_many.assert_not_called()

    def test_release_restriction_requires_current_release_and_provenance_survives(self):
        self.add(applicable_release="R2")
        query = f"Failed Step: {STEP}\nError: {ERROR}"
        self.assertEqual(self.search(query)["candidates"], [])
        self.assertEqual(self.search(query + "\nRelease: R1")["candidates"], [])
        candidates = self.search(query + "\nRelease: R2")["candidates"]
        self.assertEqual(len(candidates), 1)
        details = workflow._source_details({"candidates": candidates})[0]
        self.assertEqual(details["document_version"], "2")
        self.assertEqual(details["provenance"], META["sources"])

    def test_manual_upload_context_cannot_silently_override_the_file(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            documents.add_document("sop.md", content(), "", "sop", {"step": "Different step"}, "tester")
        self.assertEqual(documents.list_documents(), [])

    def test_posting_expired_okf_produces_a_review_notice_without_the_procedure(self):
        state = {"settings": {**DEFAULTS, "publish_enabled": True, "dry_run": False},
                 "publish_requested": True, "id": "example", "actor": "tester", "issue_key": "SAC-100",
                 "tier": "high", "issue": {"key": "SAC-100", "updated": "2026-10-20"},
                 "comment_body": ACTION,
                 "candidates": [{"okf": {"type": "Playbook", "stale_after": "2000-01-01T00:00:00Z"}}]}
        state["settings"]["public_base_url"] = "https://falloutassist.example"
        with patch.object(workflow, "feedback_secret", return_value="secret"), \
             patch.object(storage, "publication", return_value=None), \
             patch.object(storage, "save_publication"), \
             patch.object(storage, "update_investigation_status"), \
             patch.object(storage, "update_investigation_review_comment") as update, \
             patch.object(storage, "audit"), patch.object(workflow, "_jira") as factory:
            jira = factory.return_value
            jira.existing_comment.return_value = None
            jira.publish_comment.return_value = "comment-1"
            result = workflow._publish_impl(state)
        self.assertTrue(result["review_required"])
        self.assertEqual(result["tier"], "low")
        self.assertIn("Manual review required", result["comment_body"])
        self.assertNotIn(ACTION, result["comment_body"])
        jira.publish_comment.assert_called_once_with("SAC-100", result["comment_body"], "")
        update.assert_called_once_with("example", result["comment_body"])

    def test_lifecycle_review_notice_is_saved_with_low_tier_and_review_flag(self):
        storage.save_investigation({"id": "example", "issue_key": "SAC-100", "issue_updated": "today",
            "tier": "high", "status": "preview", "reasons": [], "source_keys": [],
            "settings": {"review_required": False}, "comment_body": ACTION}, "tester", {})
        storage.update_investigation_review_comment("example", "Manual review required")
        saved = storage.investigation("example")
        self.assertEqual(saved["tier"], "low")
        self.assertEqual(saved["comment_body"], "Manual review required")
        self.assertTrue(json.loads(saved["settings_json"])["review_required"])

    def test_existing_upload_api_template_export_and_original_download(self):
        from fastapi.testclient import TestClient
        from falloutassist_next import web
        with patch.dict(os.environ, {"SESSION_SECRET": "isolated-okf-test-key"}):
            web.app.dependency_overrides[web._admin] = lambda: {"email": "tester"}
            self.addCleanup(web.app.dependency_overrides.clear)
            with TestClient(web.app) as client:
                template = client.get("/api/documents/okf-template")
                self.assertEqual(template.status_code, 200)
                self.assertEqual(okf.parse("sop.md", template.text)[1]["status"], "draft")
                csrf = {"x-csrf-token": client.get("/api/session").json()["csrf"]}
                response = client.post("/api/documents", files={"file": ("sop.md", content())}, data={"kind": "sop"}, headers=csrf)
                self.assertEqual(response.status_code, 200, response.text)
                identifier = response.json()["id"]
                self.assertEqual(client.get(f"/api/documents/{identifier}/file").content, content())
                exported = client.get(f"/api/documents/{identifier}/okf")
                self.assertEqual(exported.status_code, 200)
                self.assertEqual(okf.parse("export.md", exported.text)[1]["sources"], META["sources"])
                self.assertEqual(client.get("/api/documents/missing/okf").status_code, 404)

    def test_plain_document_exports_as_draft_without_inventing_verification(self):
        item = documents.add_document("source.txt", BODY.encode(), "Original reference", "document", {"step": STEP, "error": ERROR}, "tester")
        body, meta = okf.parse("converted.md", documents.export_okf(item, "https://app.example/original"))
        self.assertEqual(body, BODY)
        self.assertEqual(meta["status"], "draft")
        self.assertEqual(meta["sources"][0]["resource"], "https://app.example/original")
        self.assertNotIn("verified", meta)

    def test_export_does_not_add_a_conflicting_error_alias(self):
        meta = {"type": "Playbook", "error": "account exists", "error_code": "409"}
        item = {"context": {"error": "409 | account exists", "okf": meta},
                "text_content": BODY, "title": "Source", "kind": "sop"}
        exported = documents.export_okf(item, "https://app.example/original")
        parsed = okf.parse("export.md", exported)[1]
        self.assertNotIn("error_description", parsed)
        self.assertEqual(okf.context_values(parsed)["error"], "409 | account exists")


if __name__ == "__main__":
    unittest.main()
