"""Durable asynchronous review checks with no real Jira or model operations."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from falloutassist_next import progressive_reviews as reviews, storage, workflow
from falloutassist_next.plugins import registry


class ProgressiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        original = storage.connect
        for target in (patch.object(storage, "database_backend", return_value="sqlite"),
                       patch.object(storage, "connect", side_effect=lambda: original(Path(temp.name) / "jobs.sqlite3"))):
            target.start()
            self.addCleanup(target.stop)
        storage.initialize()

    def job(self, publish=False):
        row = storage.create_progressive_review("SAC-100", "old", "tester", publish)
        return storage.progressive_review(row["id"])

    def result(self):
        return {"issue_key": "SAC-100", "investigation_id": "inv-1", "status": "preview", "tier": "medium",
                "comment_body": "Suggested workaround. Human review required.", "review_required": True,
                "retrieval_route": [{"stage": "rovo_mcp", "status": "success"}],
                "issue_context_hash": "private-internal-hash", "issue_updated": "old"}

    def test_submit_returns_immediately_and_reuses_an_active_job(self):
        with patch.object(reviews, "dispatch"), patch.object(workflow, "investigate") as investigate:
            first = reviews.submit("sac-100", "tester")
            second = reviews.submit("SAC-100", "tester")
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(first["status"], "queued")
        investigate.assert_not_called()

    def test_one_configured_local_mcp_workflow_is_run_and_published_once(self):
        job = self.job(True)
        value = {**self.result(), "status": "published", "comment_id": "comment-1"}
        with patch.object(workflow, "investigate", return_value=value) as investigate:
            reviews._run(job["id"])
        investigate.assert_called_once_with("SAC-100", "tester", publish=True, recheck_publish_settings=True)
        result = reviews.public_job(job["id"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["comment_status"], "published")
        self.assertEqual(result["result"]["comment_id"], "comment-1")
        self.assertEqual(result["result"]["retrieval_route"][0]["stage"], "rovo_mcp")
        self.assertNotIn("rovo_status", result)
        self.assertNotIn("private-internal-hash", str(result))

    def test_completed_result_survives_restart_without_repeating_publication(self):
        job = self.job(True)
        storage.update_progressive_review(job["id"], status="running", local_status="completed",
            local_json=json.dumps(self.result()), rovo_status="running")
        storage.recover_progressive_reviews()
        with patch.object(workflow, "investigate") as investigate:
            reviews._run(job["id"])
        investigate.assert_not_called()
        self.assertEqual(reviews.public_job(job["id"])["status"], "completed")
        self.assertEqual(storage.progressive_review(job["id"])["rovo_status"], "skipped")

    def test_a_retired_loading_result_is_replaced_by_a_current_review(self):
        job = self.job()
        storage.update_progressive_review(job["id"], status="running", local_status="completed",
            local_json=json.dumps({**self.result(), "comment_body": "Rovo agent suggestion is loading"}))
        with patch.object(workflow, "investigate", return_value=self.result()) as investigate:
            reviews._run(job["id"])
        investigate.assert_called_once()
        self.assertNotIn("is loading", reviews.public_job(job["id"])["result"]["comment_body"])

    def test_failure_is_terminal_and_does_not_expose_private_exception_details(self):
        job = self.job()
        with patch.object(workflow, "investigate", side_effect=RuntimeError("private-credential")):
            reviews._run(job["id"])
        result = reviews.public_job(job["id"])
        self.assertEqual(result["status"], "failed")
        self.assertNotIn("private-credential", str(result))

    def test_queue_is_bounded_and_scan_can_join_a_dashboard_job(self):
        first = self.job(True)
        joined = storage.create_progressive_review("SAC-100", "new", "worker", True, "scan-context")
        self.assertEqual(joined["id"], first["id"])
        self.assertEqual(storage.progressive_review(first["id"])["scan_context_hash"], "scan-context")
        with storage.connect() as db:
            for number in range(101, 200):
                db.execute("INSERT INTO progressive_reviews(id,issue_key,actor,status,created_at,updated_at) VALUES (?,?,?,?,?,?)",
                           (str(number), "SAC-" + str(number), "tester", "queued", storage.utc_now(), storage.utc_now()))
        with self.assertRaises(RuntimeError):
            storage.create_progressive_review("SAC-200", "", "tester", False)

    def test_scan_queues_review_without_marking_it_processed(self):
        from falloutassist_next import service
        jira = Mock()
        jira.inflow_issues.return_value = [{"key": "SAC-100", "updated": "old"}]
        with patch.object(service, "_jira", return_value=jira), patch.object(service, "_harvest_jira_feedback", return_value=False), \
             patch.object(reviews, "submit", return_value={"id": "job"}) as submit:
            result = service.scan_once()
        self.assertEqual(result["queued"], 1)
        self.assertTrue(submit.call_args.kwargs["publish"])
        self.assertIsNone(storage.scan_record("SAC-100"))

    def test_own_comment_update_does_not_hide_a_changed_ticket_context(self):
        job, result = self.job(True), self.result()
        job["scan_context_hash"] = "settings"
        result["issue_context_hash"] = hashlib.sha256(b"original").hexdigest()
        jira = Mock()
        jira.issue.return_value = ({}, {"query_text": "changed", "updated": "new"})
        with patch.object(registry, "get", return_value=jira):
            reviews._update_scan_record(job, result)
        self.assertIsNone(storage.scan_record("SAC-100"))
        jira.issue.return_value = ({}, {"query_text": "original", "updated": "new"})
        with patch.object(registry, "get", return_value=jira):
            reviews._update_scan_record(job, result)
        self.assertEqual(storage.scan_record("SAC-100")["issue_updated"], "new")

    def test_saved_investigation_can_find_its_review_job(self):
        job = self.job()
        storage.update_progressive_review(job["id"], local_json=json.dumps(self.result()))
        self.assertEqual(storage.progressive_review_for_investigation("SAC-100", "inv-1"), job["id"])


if __name__ == "__main__":
    unittest.main()
