"""One read-only FalloutAssist package; no external synthesis branch."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from falloutassist_next import knowledge_router as router, storage, workflow


class KnowledgeRouterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        original = storage.connect
        for target in (patch.object(storage, "database_backend", return_value="sqlite"),
                       patch.object(storage, "connect", side_effect=lambda: original(Path(temp.name) / "jobs.sqlite3")),
                       patch.object(router, "_dispatch_locked")):
            target.start()
            self.addCleanup(target.stop)
        storage.initialize()

    def test_job_runs_one_workflow_without_publishing_and_preserves_citations(self):
        accepted = router.submit("SAC-100", "service")
        result = {"tier": "medium", "review_required": True, "draft": {"steps": [{"text": "Check the plan", "source_key": "SAC-1"}]},
                  "source_keys": ["SAC-1"], "source_details": [{"key": "SAC-1", "origins": ["local", "rovo"]}],
                  "retrieval_route": [{"stage": "rovo_mcp", "status": "success"}],
                  "context_summary": {"related_open_tickets": {"tickets": [{"key": "SAC-2"}]}}}
        with patch.object(workflow, "investigate", return_value=result) as investigate:
            router._run(accepted["job_id"])
        investigate.assert_called_once_with("SAC-100", "service", False)
        job = router.get_job(accepted["job_id"])
        self.assertEqual(job["status"], "ready")
        self.assertEqual(set(job["result"]["proposals"]), {"falloutassist"})
        self.assertTrue(job["result"]["proposals"]["falloutassist"]["review_required"])
        self.assertEqual(job["result"]["proposals"]["falloutassist"]["source_keys"], ["SAC-1"])
        self.assertFalse(job["result"]["execution_guidance"]["may_execute"])

    def test_active_jobs_deduplicate_and_queue_stays_bounded(self):
        first = router.submit("SAC-100", "service")
        self.assertEqual(router.submit("sac-100", "service")["job_id"], first["job_id"])
        with patch.object(router, "MAX_QUEUED_JOBS", 1), self.assertRaises(RuntimeError):
            router.submit("SAC-101", "service")

    def test_workflow_failure_finishes_without_waiting_for_another_proposal(self):
        job = router.submit("SAC-100", "service")
        with patch.object(workflow, "investigate", side_effect=RuntimeError("private-credential")):
            router._run(job["job_id"])
        result = router.get_job(job["job_id"])
        self.assertEqual(result["status"], "failed")
        self.assertNotIn("private-credential", str(result))
        self.assertEqual(set(result["progress"]), {"falloutassist"})

    def test_legacy_results_expose_only_the_falloutassist_proposal(self):
        storage.save_integration_secret(router._LEGACY_JOB_PREFIX + "old", {"job_id": "old", "status": "partial",
            "result": {"proposals": {"falloutassist": {"status": "completed"}, "rovo_a2a": {"text": "retired"}}}})
        result = router.get_job("old")
        self.assertEqual(result["status"], "ready")
        self.assertNotIn("retired", str(result))
        self.assertEqual(set(result["result"]["proposals"]), {"falloutassist"})

    def test_restart_migrates_legacy_queue_and_runs_only_current_workflow(self):
        storage.save_integration_secret(router._LEGACY_JOB_PREFIX + "old", {"job_id": "old", "issue_key": "SAC-100",
            "actor": "service", "status": "running", "created_at": storage.utc_now()})
        storage.save_integration_secret(router._LEGACY_QUEUE_KEY, {"job_ids": ["old"]})
        router.resume_pending()
        self.assertEqual(storage.integration_secret(router.QUEUE_KEY)["job_ids"], ["old"])
        self.assertEqual(storage.integration_secret(router.JOB_PREFIX + "old")["status"], "queued")


if __name__ == "__main__":
    unittest.main()
