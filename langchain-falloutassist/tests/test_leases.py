"""Ingestion lease ownership, renewal, fencing and crash recovery."""
import json
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from falloutassist_next import leases, service, storage


class LeaseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        connect = storage.connect
        for patcher in (patch.object(storage, "database_backend", return_value="sqlite"),
                        patch.object(storage, "connect",
                                     side_effect=lambda: connect(Path(temporary.name) / "leases.sqlite3"))):
            patcher.start()
            self.addCleanup(patcher.stop)
        storage.initialize()

    def expire(self, name="jira_ingest"):
        past = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
        with storage.connect() as db:
            db.execute("UPDATE leases SET expires_at=? WHERE name=?", (past, name))

    def test_two_workers_cannot_hold_the_ingest_lease_together(self):
        first, second = leases.HeldLease("jira_ingest"), leases.HeldLease("jira_ingest")
        self.assertTrue(first.acquire())
        self.addCleanup(first.release)
        self.assertFalse(second.acquire())
        self.assertFalse(storage.claim_lease("jira_ingest", "other", 60))
        self.assertEqual(storage.lease_info("jira_ingest")["holder"], first.holder)

    def test_concurrent_ingest_runs_are_rejected_as_busy(self):
        held = leases.HeldLease("jira_ingest")
        self.assertTrue(held.acquire())
        self.addCleanup(held.release)
        with patch.object(service, "_jira", side_effect=AssertionError("must not ingest")):
            result = service.ingest_once("tester")
        self.assertEqual(result["busy"], True)
        self.assertEqual(service.ingestion_state()["state"], "waiting_for_lease")

    def test_expired_lease_from_a_crashed_worker_is_recoverable(self):
        crashed = leases.HeldLease("jira_ingest")
        self.assertTrue(crashed.acquire())
        crashed._stop.set()  # Process killed: no renewal and no release.
        self.expire()
        replacement = leases.HeldLease("jira_ingest")
        self.assertTrue(replacement.acquire())
        self.addCleanup(replacement.release)
        # The crashed owner cannot renew, release or keep writing.
        self.assertFalse(storage.renew_lease("jira_ingest", crashed.holder, 300))
        crashed._last_check = 0
        self.assertFalse(crashed.alive())
        self.assertFalse(storage.release_lease("jira_ingest", crashed.holder))
        self.assertEqual(storage.lease_info("jira_ingest")["holder"], replacement.holder)

    def test_expired_owner_cannot_renew_even_before_replacement(self):
        held = leases.HeldLease("jira_ingest")
        self.assertTrue(held.acquire())
        held._stop.set()
        self.expire()
        self.assertFalse(storage.renew_lease("jira_ingest", held.holder, 300))

    def test_graceful_shutdown_releases_the_lease_immediately(self):
        with leases.HeldLease("jira_ingest") as held:
            self.assertTrue(held.acquire())
        self.assertIsNone(storage.lease_info("jira_ingest"))
        self.assertTrue(leases.HeldLease("jira_ingest").acquire())

    def test_sigterm_during_ingest_releases_and_records_failure(self):
        class Plugin:
            def ingest(self, heartbeat, actor, full):
                raise SystemExit(143)  # worker.py turns SIGTERM into SystemExit
        with patch.object(service, "_jira", return_value=Plugin()), self.assertRaises(SystemExit):
            service.ingest_once("worker")
        self.assertIsNone(storage.lease_info("jira_ingest"))
        state = service.ingestion_state()
        self.assertEqual((state["state"], state["last_run"]["error_type"]), ("failed", "SystemExit"))

    def test_abrupt_end_is_reported_as_failed_once_the_lease_expires(self):
        held = leases.HeldLease("jira_ingest")
        self.assertTrue(held.acquire())
        held._stop.set()
        storage.set_state(service.INGEST_RUN_STATE, json.dumps({"state": "running"}))
        self.assertEqual(service.ingestion_state()["state"], "running")
        self.expire()
        state = service.ingestion_state()
        self.assertEqual((state["state"], state["last_run"]["error_type"]), ("failed", "ProcessEnded"))

    def test_slow_external_call_keeps_ownership_through_background_renewal(self):
        held = leases.HeldLease("jira_ingest", ttl=1, renew_every=0.2, max_stall=30)
        self.assertTrue(held.acquire())
        self.addCleanup(held.release)
        time.sleep(1.6)  # Longer than the TTL, e.g. an embedding batch retry.
        self.assertFalse(storage.claim_lease("jira_ingest", "other", 60))
        self.assertTrue(held.alive())

    def test_stalled_run_stops_renewing_and_its_writes_are_fenced(self):
        held = leases.HeldLease("jira_ingest", ttl=1, renew_every=0.2, max_stall=0.3)
        self.assertTrue(held.acquire())
        time.sleep(1.6)  # No progress: renewal stops and the lease expires.
        self.assertEqual(leases.lease_state("jira_ingest", stall_seconds=0)["state"], "expired")
        replacement = leases.HeldLease("jira_ingest")
        self.assertTrue(replacement.acquire())
        self.addCleanup(replacement.release)
        held._last_check = 0
        with self.assertRaises(leases.LeaseLost):
            held.require()
        held.release()
        self.assertEqual(storage.lease_info("jira_ingest")["holder"], replacement.holder)

    def test_ingest_stops_writing_when_ownership_is_lost(self):
        from falloutassist_next import plugins
        issue = {"key": "SAC-1", "fields": {"updated": "2026-10-01T00:00:00.000+0000",
                 "summary": "Failed Step: Activate", "status": {"name": "Resolved"}, "comment": {"comments": []}}}
        with patch.object(plugins, "required_env", return_value="project=SAC"), \
                patch.object(plugins.JiraPlugin, "_iter_search", return_value=iter([issue])), \
                patch.object(plugins, "HistoryIndex") as index, \
                self.assertRaisesRegex(RuntimeError, "lease was lost"):
            plugins.JiraPlugin().ingest(heartbeat=lambda: False)
        index.return_value.upsert_many.assert_not_called()
        self.assertIsNone(storage.source_document("SAC-1"))

    def test_lease_state_reports_a_live_lease_without_progress_as_recoverable(self):
        held = leases.HeldLease("jira_ingest")
        self.assertTrue(held.acquire())
        self.addCleanup(held.release)
        old = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        with storage.connect() as db:
            db.execute("UPDATE leases SET progress_at=? WHERE name='jira_ingest'", (old,))
        self.assertEqual(leases.lease_state("jira_ingest")["state"], "stale_recoverable")


if __name__ == "__main__":
    unittest.main()
