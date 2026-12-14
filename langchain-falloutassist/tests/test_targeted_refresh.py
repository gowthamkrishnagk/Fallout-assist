"""Allowlisted ticket refresh: dry run, scoped writes, no pruning, convergence."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from falloutassist_next import fallout_context, leases, plugins, service, storage

STEP = "Nokia IMSI Changeover PD DESIM"
NEW_ERROR = ("Provisioning rolled back due to error 36502- External error. MTAS Provisioning Error; "
             "NE fault code: 4006. Reason: External Error. - [Processed by PG Node: prmiedapg01-3] "
             "in task GetMMTelSubscription")
OLD_ERROR = "Provisioning failed during rollback due to error 2001 FORMAT ERROR The XML format is not valid."
BODY = "|Cause|Replace active sim with wearable is incorrect order|\n|Solution applied|Cancelled the incorrect order in Salesforce|"


def issue(key, bot_format="- *{}*: {}"):
    line = lambda name, value: bot_format.format(name, value)
    bot = "\n".join(["Update from Salesforce:", line("OrderStepId", "item-1"),
                     line("PR_Error_Description__c", NEW_ERROR), line("LastModifiedDate", "2026-10-28T00:57:37.000+0000"),
                     "This data was updated by the LCPR Order Fallout Tickets Bot."])
    return {"key": key, "fields": {
        "summary": f"Failed Step: {STEP}", "created": "2026-10-27T20:11:47.510-0400",
        "updated": "2026-10-27T21:00:29.000-0400", "resolutiondate": "2026-10-27T20:59:38.694-0400",
        "status": {"name": "Resolved"}, "reporter": {"accountId": "bot", "displayName": "SAC BOT"},
        "assignee": {"accountId": "engineer"}, "labels": ["STEP_item-1"],
        fallout_context.FIELDS["step"]: STEP, fallout_context.FIELDS["error"]: OLD_ERROR,
        "comment": {"total": 2, "comments": [
            {"id": "5770923", "author": {"accountId": "bot", "displayName": "SAC BOT"},
             "created": "2026-10-27T20:59:18.334-0400", "body": bot},
            {"id": "5770924", "author": {"accountId": "engineer"}, "created": "2026-10-27T20:59:30.000-0400",
             "body": BODY}]}}}


class TargetedRefreshTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        connect = storage.connect
        for mock in (patch.object(storage, "database_backend", return_value="sqlite"),
                     patch.object(storage, "connect", side_effect=lambda: connect(Path(temporary.name) / "r.sqlite3")),
                     patch.object(plugins.JiraPlugin, "base_url", return_value="https://jira.invalid")):
            mock.start()
            self.addCleanup(mock.stop)
        storage.initialize()
        self.plugin = plugins.JiraPlugin()
        self.index = patch.object(plugins, "HistoryIndex").start()
        self.addCleanup(patch.stopall)
        # The real index reports each source once its vectors are active.
        complete = lambda keys, guard=None, on_done=None: [on_done(key) for key in keys if on_done]
        self.index.return_value.upsert_many.side_effect = lambda items, guard=None, on_done=None: complete(
            [i["source_key"] for i in items], guard, on_done)
        self.index.return_value.delete_many.side_effect = complete
        # Stored with the pre-fix parser: the stale structured error 2001.
        for key in ("SAC-900001", "SAC-9"):
            storage.upsert_document({"source_key": key, "source_type": "ticket", "issue_updated": "old",
                                     "summary": f"Failed Step: {STEP}", "step": STEP, "error": OLD_ERROR,
                                     "body": BODY, "url": "https://jira.invalid/browse/" + key,
                                     "content_hash": "old", "metadata": {}}, "high", [])

    def run_refresh(self, keys, returned, **kwargs):
        with patch.object(self.plugin, "_iter_search", return_value=iter(copy.deepcopy(returned))):
            return self.plugin.refresh_issues(keys, **kwargs)

    def test_dry_run_reports_the_corrected_error_without_writing(self):
        report = self.run_refresh(["SAC-900001"], [issue("SAC-900001")])
        self.assertEqual(report["changes"]["SAC-900001"]["error"]["after"][:60], NEW_ERROR[:60])
        self.assertTrue(report["changes"]["SAC-900001"]["reembed"])
        self.assertEqual(storage.source_document("SAC-900001")["error"], OLD_ERROR)
        self.index.return_value.upsert_many.assert_not_called()
        self.assertEqual(report["stale_records"]["stale_context_schema"], 2)

    def test_apply_writes_only_allowlisted_keys_and_never_prunes(self):
        report = self.run_refresh(["sac-900001", "SAC-404"], [issue("SAC-900001"), issue("SAC-9")], dry_run=False)
        self.assertEqual(report["updated"], ["SAC-900001"])
        self.assertEqual(report["not_found"], ["SAC-404"])
        self.assertEqual(storage.source_document("SAC-900001")["error"], NEW_ERROR)
        # A returned ticket outside the allowlist and unrelated records are untouched.
        self.assertEqual(storage.source_document("SAC-9")["error"], OLD_ERROR)
        written = [item["source_key"] for call in self.index.return_value.upsert_many.call_args_list
                   for item in call.args[0]]
        self.assertEqual(written, ["SAC-900001"])
        self.index.return_value.reset.assert_not_called()
        self.index.return_value.delete.assert_not_called()
        self.assertEqual(plugins._index_pending(), set())

    def test_interrupted_vector_write_is_redone_by_the_next_run(self):
        self.index.return_value.upsert_many.side_effect = RuntimeError("embedding service down")
        with self.assertRaises(RuntimeError):
            self.run_refresh(["SAC-900001"], [issue("SAC-900001")], dry_run=False)
        self.assertEqual(plugins._index_pending(), {"SAC-900001"})
        self.index.return_value.upsert_many.side_effect = lambda items, guard=None, on_done=None: [
            on_done(i["source_key"]) for i in items if on_done]
        # The scheduled ingest sees the pending key and re-embeds it even though the row is current.
        with patch.object(plugins, "required_env", return_value="project=SAC"), \
                patch.object(storage, "all_document_keys", return_value=["SAC-900001", "SAC-9"]), \
                patch.object(self.plugin, "_iter_search",
                             return_value=iter([issue("SAC-900001"), copy.deepcopy(issue("SAC-9"))])):
            self.plugin.ingest()
        written = [item["source_key"] for call in self.index.return_value.upsert_many.call_args_list
                   for item in call.args[0]]
        self.assertIn("SAC-900001", written)
        self.assertEqual(plugins._index_pending(), set())

    def test_unchanged_vector_text_is_not_re_embedded(self):
        self.run_refresh(["SAC-900001"], [issue("SAC-900001")], dry_run=False)
        self.index.return_value.upsert_many.reset_mock()
        report = self.run_refresh(["SAC-900001"], [issue("SAC-900001")], dry_run=False)
        self.assertNotIn("SAC-900001", report["changes"])
        written = [item for call in self.index.return_value.upsert_many.call_args_list for item in call.args[0]]
        self.assertEqual(written, [])

    def test_dry_run_counts_the_rows_an_apply_would_rewrite(self):
        # A metadata-only change (here only the stored hash differs) is invisible in the
        # step/error diff, yet an apply rewrites the row; the preview must say so.
        self.run_refresh(["SAC-900001"], [issue("SAC-900001")], dry_run=False)
        with storage.connect() as db:
            db.execute("UPDATE source_docs SET content_hash='stale' WHERE source_key='SAC-900001'")
        preview = self.run_refresh(["SAC-900001", "SAC-9"], [issue("SAC-900001"), issue("SAC-9")])
        self.assertEqual(preview["updated"], [])  # nothing was written
        self.assertEqual(sorted(preview["would_update"]), sorted(["SAC-900001", "SAC-9"]))
        self.assertEqual(preview["would_reembed"], ["SAC-9"])
        current = self.run_refresh(["SAC-900001"], [issue("SAC-900001")], dry_run=False)
        self.assertNotIn("would_update", current)
        self.assertEqual(self.run_refresh(["SAC-900001"], [issue("SAC-900001")])["would_leave_unchanged"],
                         ["SAC-900001"])

    def test_refresh_holds_the_ingest_lease_and_rejects_bad_keys(self):
        held = leases.HeldLease("jira_ingest")
        self.assertTrue(held.acquire())
        self.addCleanup(held.release)
        self.assertTrue(service.refresh_tickets(["SAC-1"], dry_run=False)["busy"])
        with self.assertRaises(ValueError):
            self.plugin.refresh_issues(["SAC-1 OR project = X"])


if __name__ == "__main__":
    unittest.main()
