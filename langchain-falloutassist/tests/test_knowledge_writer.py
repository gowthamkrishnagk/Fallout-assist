"""Knowledge writer: Jira → 8010-shape ticket index → outbox → Synapt, without the 8010 index."""
import copy
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from falloutassist_next import knowledge_writer as kw
from falloutassist_next import storage, synapt_export, ticket_index

ENGINEER = {"accountId": "eng", "displayName": "Asha Engineer"}
FIX = ("=== FIX ===\nRoot Cause: stale ReliesOn item\n# Open the ReliesOn item.\n"
       "# Change its Action field to Disconnect.\n# Retry the failed step.\n=== END ===")
DESC = "*Order Reason:* Change Plan\n*Order Type:* Change\n*Error Description:* 14081 | Plan instance already cancelled"


def raw_issue(key, body=FIX, updated="2026-12-12T10:00:00.000+0000"):
    return {"key": key, "fields": {
        "summary": "ORDER_FALLOUT: 17875550107 Failed Step: Cancel Addon WITH PRORATION in Aria",
        "description": DESC, "status": {"name": "Closed"}, "assignee": ENGINEER, "updated": updated,
        "comment": {"comments": [{"id": "1", "author": ENGINEER, "created": "2026-12-12T09:59:00.000+0000",
                                  "body": body}]}}}


class FakePlugin:
    def __init__(self, issues):
        self.issues, self.calls = issues, []

    @staticmethod
    def base_url():
        return "https://jira.invalid"

    def _iter_search(self, jql, fields, limit=0, *, expand=""):
        self.calls.append((jql, fields, expand))
        return iter(copy.deepcopy(self.issues))


class FakeClient:
    def __init__(self, ingest=None, status=None):
        self.calls, self._ingest, self._status = [], ingest, status

    def call(self, name, arguments=None, *, allow_write=False):
        self.calls.append((name, arguments, allow_write))
        if name == "trident_ingest":
            assert allow_write
            return self._ingest(arguments) if self._ingest else {"job_id": f"job-{len(self.calls)}"}
        if name == "trident_ingest_status":
            return self._status(arguments) if self._status else {"status": "completed"}
        raise AssertionError(name)


class KnowledgeWriterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        connect = storage.connect
        for mock in (patch.object(storage, "database_backend", return_value="sqlite"),
                     patch.object(storage, "connect", side_effect=lambda: connect(Path(temporary.name) / "k.sqlite3"))):
            mock.start()
            self.addCleanup(mock.stop)
        storage.initialize()
        self.past = (datetime(2026, 12, 1, tzinfo=timezone.utc)).timestamp()

    def sync(self, issues, **kwargs):
        return ticket_index.sync(plugin=FakePlugin(issues), jql="project = SAC", **kwargs)

    def outbox(self):
        with storage.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM synapt_outbox ORDER BY doc_key, version")]

    # ── ticket index ────────────────────────────────────────────────────────
    def test_sync_uses_the_8010_request_and_is_incremental(self):
        plugin = FakePlugin([raw_issue("SAC-1"), raw_issue("SAC-2", body="ok")])
        report = ticket_index.sync(plugin=plugin, jql="project = SAC")
        self.assertEqual(plugin.calls, [("project = SAC ORDER BY updated DESC", ticket_index.FIELDS, "changelog")])
        self.assertEqual((report["changed"], report["records"], report["without_resolution"]), (2, 1, 1))
        again = self.sync([raw_issue("SAC-1"), raw_issue("SAC-2", body="ok")])
        self.assertEqual((again["changed"], again["up_to_date"]), (0, 2))
        windowed = FakePlugin([raw_issue("SAC-1", updated="2026-12-13T10:00:00.000+0000")])
        ticket_index.sync(plugin=windowed, jql="project = SAC", since_minutes=180)
        self.assertIn("AND updated >= -180m ORDER BY", windowed.calls[0][0])
        self.assertEqual(ticket_index.counts()["tickets"], 2)          # windowed: no prune
        self.sync([raw_issue("SAC-1", updated="2026-12-13T10:00:00.000+0000")])
        self.assertEqual(ticket_index.counts()["tickets"], 1)          # full scope: SAC-2 pruned

    # ── enqueue ─────────────────────────────────────────────────────────────
    def test_enqueue_renders_exactly_what_synapt_export_renders(self):
        self.sync([raw_issue("SAC-1")])
        report = kw.enqueue(kw._new_report(), since=self.past)
        self.assertEqual(report["queued"], 1)
        [row] = self.outbox()
        meta = ticket_index.records_for_keys(["SAC-1"])[0]
        self.assertEqual(row["content"], synapt_export.render(meta))
        self.assertEqual(row["content_hash"], synapt_export.content_hash(row["content"]))
        self.assertEqual((row["filename"], row["status"]), ("SAC-1.md", "queued"))
        # Nothing changed: the watermark means nothing is read again.
        self.assertEqual(kw.enqueue(kw._new_report())["records_read"], 0)

    def test_cutoff_leaves_history_to_the_backfill(self):
        self.sync([raw_issue("SAC-1")])
        future = (datetime(2027, 1, 1, tzinfo=timezone.utc)).timestamp()
        report = kw.enqueue(kw._new_report(), since=future)
        self.assertEqual((report["queued"], report["before_cutoff"]), (0, 1))
        back = kw.backfill(10)
        self.assertEqual(back["queued"], 1)
        self.assertEqual(self.outbox()[0]["priority"], kw.PRIORITY_BACKFILL)

    def test_manifest_of_the_8010_sync_prevents_resending(self):
        self.sync([raw_issue("SAC-1"), raw_issue("SAC-2")])
        meta = {m["key"]: m for m in ticket_index.records_for_keys(["SAC-1", "SAC-2"])}
        manifest = {"SAC-1": {"hash": synapt_export.content_hash(synapt_export.render(meta["SAC-1"])),
                              "pushed": True, "at": "2026-12-12T11:00:00+00:00"},
                    "SAC-2": {"hash": "0000000000000000", "pushed": True, "at": "2026-12-12T11:00:00+00:00"}}
        self.assertEqual(kw.import_manifest(manifest), 2)
        report = kw.enqueue(kw._new_report(), since=self.past)
        self.assertEqual((report["unchanged"], report["queued_versions"]), (1, 1))
        edited = [r for r in self.outbox() if r["status"] == "queued"]
        self.assertEqual([(r["doc_key"], r["version"], r["filename"]) for r in edited], [("SAC-2", 2, "SAC-2.v2.md")])
        self.assertTrue(edited[0]["content"].endswith("- Version: 2\n"))

    def test_unsent_edit_replaces_the_queued_text(self):
        self.sync([raw_issue("SAC-1")])
        kw.enqueue(kw._new_report(), since=self.past)
        self.sync([raw_issue("SAC-1", body=FIX.replace("Retry", "Re-trigger"), updated="2026-12-13T10:00:00.000+0000")])
        report = kw.enqueue(kw._new_report())
        self.assertEqual(report["requeued"], 1)
        [row] = self.outbox()
        self.assertIn("Re-trigger", row["content"])
        self.assertEqual(row["version"], 1)

    # ── send / confirm ──────────────────────────────────────────────────────
    def queue(self, *keys):
        self.sync([raw_issue(k) for k in keys])
        kw.enqueue(kw._new_report(), since=self.past)

    def test_send_and_confirm(self):
        self.queue("SAC-1", "SAC-2")
        client = FakeClient()
        report = kw.send(client, 10, kw._new_report())
        self.assertEqual(report["sent"], 2)
        sent = [c for c in client.calls if c[0] == "trident_ingest"]
        self.assertEqual({c[1]["filename"] for c in sent}, {"SAC-1.md", "SAC-2.md"})
        self.assertEqual(sent[0][1]["document_type"], "sop")
        self.assertEqual({r["status"] for r in self.outbox()}, {"accepted"})
        kw.confirm(client, report)
        self.assertEqual(report["indexed"], 2)
        self.assertEqual({r["status"] for r in self.outbox()}, {"indexed"})

    def test_rate_limit_stops_the_batch(self):
        self.queue("SAC-1", "SAC-2")
        def limited(_args):
            raise RuntimeError("HTTP 429: Retry after 61 seconds")
        report = kw.send(FakeClient(ingest=limited), 10, kw._new_report())
        self.assertTrue(report["rate_limited_until"])
        rows = self.outbox()
        self.assertEqual(sum(1 for r in rows if r["next_attempt_at"]), 1)
        self.assertEqual({r["status"] for r in rows}, {"queued"})
        self.assertEqual(kw.send(FakeClient(), 10, kw._new_report())["sent"], 1)   # the other is not due yet

    def test_missing_grant_stops_and_repeated_errors_go_dead(self):
        self.queue("SAC-1", "SAC-2")
        def denied(_args):
            raise RuntimeError("HTTP 403 forbidden")
        report = kw.send(FakeClient(ingest=denied), 10, kw._new_report())
        self.assertIn("stopped: the Synapt client lacks ingest access", report["send_errors"])
        self.assertEqual(sum(1 for r in self.outbox() if r["status"] == "failed"), 1)
        def broken(_args):
            raise RuntimeError("boom")
        for _ in range(kw.MAX_ATTEMPTS):
            with storage.connect() as db:
                db.execute("UPDATE synapt_outbox SET next_attempt_at=''")
            kw.send(FakeClient(ingest=broken), 10, kw._new_report())
        self.assertEqual({r["status"] for r in self.outbox()}, {"dead"})

    def test_rejected_job_is_recorded(self):
        self.queue("SAC-1")
        client = FakeClient(status=lambda args: {"result": {"status": "FAILED", "detail": "bad"}})
        report = kw.send(client, 10, kw._new_report())
        kw.confirm(client, report)
        self.assertEqual(self.outbox()[0]["status"], "rejected")

    # ── run ─────────────────────────────────────────────────────────────────
    @patch.dict("os.environ", {"KNOWLEDGE_INGEST_JQL": "project = SAC"})
    def test_run_once_dry_run_sends_nothing_and_push_sends(self):
        plugin = FakePlugin([raw_issue("SAC-1")])
        client = FakeClient()
        report = kw.run_once("dry_run", since=self.past, client=client, plugin=plugin)
        self.assertEqual((report["queued"], report["sent"], client.calls), (1, 0, []))
        self.assertEqual(report["index"]["changed"], 1)
        report = kw.run_once("push", client=client, plugin=plugin)
        self.assertEqual((report["sent"], report["indexed"]), (1, 1))
        self.assertIn("AND updated >= -180m", plugin.calls[-1][0])      # later runs are windowed
        status = kw.status()
        self.assertEqual(status["outbox"].get("indexed"), 1)
        self.assertEqual(status["ticket_index"]["tickets"], 1)
        self.assertEqual(kw.run_once("off")["mode"], "off")


if __name__ == "__main__":
    unittest.main()
