"""Isolated reporting and context tests; no Jira, model or vector network calls."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from falloutassist_next import fallout_analytics as reports, fallout_context as context, storage
from auth_helper import sign_in
from falloutassist_next.config import DEFAULTS, validated_settings


def ticket(key="SAC-1", created="2026-10-20T12:00:00+00:00", step="Cancel addon WITH PRORATION in Aria",
           error="14047 | Invalid client plan instance identifier", status="Resolved", segment="B2C", billing="Postpaid"):
    values = {"step": step, "error": error, "account_type": segment, "billing_type": billing,
              "order_type": "Change", "order_reason": "Cancel Insurance", "reporting_area": "Order Fallout"}
    return {"key": key, "fields": {"created": created, "status": {"name": status},
             **{context.FIELDS[name]: value for name, value in values.items()}}}


def fact(issue):
    ctx = context.extract(issue)
    pattern, step, error = reports._signature(ctx["values"])
    return {"ticket_key": issue["key"], "created_at": issue["fields"]["created"],
            "status": issue["fields"]["status"]["name"], "pattern_id": pattern,
            "step": step, "error": error, "context_json": json.dumps(ctx)}


END = datetime(2026, 10, 28, tzinfo=timezone.utc)


class ContextTests(unittest.TestCase):
    def operational_issue(self):
        issue = ticket(error="2001 | XML format is not valid")
        issue["fields"].update(reporter={"accountId": "bot", "displayName": "SAC BOT"},
            labels=["STEP_item-1"], resolutiondate="2026-10-22T12:00:00Z")
        issue["fields"][context.FIELDS["step"]] = "Nokia IMSI Changeover PD DESIM"
        issue["fields"][context.FIELDS["order_reason"]] = "Replace Active SIM with Wearable"
        issue["fields"]["comment"] = {"comments": [{"id": "update-1", "created": "2026-10-21T12:01:00Z",
            "author": {"accountId": "bot", "displayName": "SAC BOT"},
            "body": "Update from Salesforce:\nOrderStepId: item-1\nPR_Error_Description__c: 36502 | Cannot get MMTel User document\nLastModifiedDate: 2026-10-21T12:00:00Z\nThis data was updated by the LCPR Order Fallout Tickets Bot."}]}
        return issue

    def test_timestamped_same_step_bot_error_supersedes_stale_field_and_preserves_lineage(self):
        from falloutassist_next.plugins import _query
        issue = self.operational_issue()
        parsed = context.extract(issue)
        self.assertEqual(parsed["values"]["error"], "36502 | Cannot get MMTel User document")
        self.assertEqual(parsed["origins"]["error"]["raw_value"], "2001 | XML format is not valid")
        self.assertEqual(parsed["origins"]["error"]["comment_id"], "update-1")
        self.assertEqual(_query(issue)[2], parsed["values"]["error"])
        self.assertEqual(parsed["conflicts"][-1]["resolved_by"], "later_same_step_salesforce_observation")

    def test_wrong_author_step_or_post_resolution_update_cannot_replace_error(self):
        import copy
        issue = self.operational_issue()
        for change in ("author", "step", "after_resolution", "missing_timestamp"):
            sample = copy.deepcopy(issue)
            comment = sample["fields"]["comment"]["comments"][0]
            if change == "author":
                comment["author"]["accountId"] = "other-account"
            elif change == "step":
                comment["body"] = comment["body"].replace("item-1", "different-item")
            elif change == "after_resolution":
                sample["fields"]["resolutiondate"] = "2026-10-21T11:00:00Z"
            else:
                comment["body"] = comment["body"].replace("LastModifiedDate:", "Unknown timestamp:")
            with self.subTest(change=change):
                self.assertEqual(context.extract(sample)["values"]["error"], "2001 | XML format is not valid")

    def test_later_explicit_field_change_wins_over_bot_observation(self):
        issue = self.operational_issue()
        issue["changelog"] = {"histories": [{"created": "2026-10-21T13:00:00Z",
            "items": [{"fieldId": context.FIELDS["error"]}]}]}
        self.assertEqual(context.extract(issue)["origins"]["error"]["kind"], "jira_field")

    def test_comment_order_and_timezone_do_not_change_latest_error(self):
        issue = self.operational_issue()
        newer = issue["fields"]["comment"]["comments"][0]
        older = {**newer, "id": "older", "created": "2026-10-21T06:01:00-0400",
                 "body": newer["body"].replace("36502 | Cannot get MMTel User document", "2001 | Earlier failure")
                                      .replace("2026-10-21T12:00:00Z", "2026-10-21T06:00:00-0400")}
        issue["fields"]["comment"]["comments"] = [newer, older]
        self.assertEqual(context.extract(issue)["origins"]["error"]["comment_id"], "update-1")

    def test_structured_values_win_and_conflicts_are_preserved(self):
        issue = ticket()
        issue["fields"]["description"] = "Account type: B2B\nOrder Type: Sales\n"
        parsed = context.extract(issue)
        self.assertEqual(parsed["values"]["account_type"], "B2C")
        self.assertEqual(parsed["origins"]["account_type"]["kind"], "jira_field")
        self.assertEqual(len(parsed["conflicts"]), 2)

    def test_missing_context_does_not_consume_next_field_or_guess(self):
        issue = ticket(segment=None)
        issue["fields"]["description"] = "Account type:\nOrder Type: Change\nBAN-CAN: 123-456"
        parsed = context.extract(issue)
        self.assertIsNone(parsed["values"]["account_type"])
        self.assertIn("account_type", parsed["unknown_fields"])

    def test_adf_preserves_table_boundaries_and_newlines(self):
        node = {"type": "table", "content": [{"type": "tableRow", "content": [
            {"type": "tableCell", "content": [{"type": "paragraph", "content": [{"type": "text", "text": "Account type"}]}]},
            {"type": "tableCell", "content": [{"type": "paragraph", "content": [{"type": "text", "text": "B2B"}]}]}]}]}
        issue = ticket(segment=None)
        issue["fields"]["description"] = node
        self.assertEqual(context.extract(issue)["values"]["account_type"], "B2B")

    def test_identifiers_normalize_but_failure_meaning_and_proration_survive(self):
        a = "11 | Group not found (ExternalId=12345-67890)"
        b = "11 | Group not found (ExternalId=54321-98765)"
        self.assertEqual(context.normalize_signature(a), context.normalize_signature(b))
        self.assertNotEqual(context.normalize_signature(a), context.normalize_signature("11 | Device not found"))
        self.assertNotEqual(fact(ticket())["pattern_id"], fact(ticket(step="Cancel addon WITHOUT PRORATION in Aria"))["pattern_id"])

    def test_migration_and_unknown_target_are_preserved(self):
        issue = ticket(step="Some new backend operation")
        issue["fields"][context.FIELDS["order_type"]] = "Migration"
        parsed = context.extract(issue)
        self.assertEqual(parsed["values"]["order_type"], "Migration")
        self.assertIsNone(parsed["values"]["target_system"])
        self.assertEqual(context.timestamp("2026-10-28T02:00:00-0400"), "2026-10-28T02:00:00-04:00")

    def test_business_mismatch_rejected_missing_context_not_invented(self):
        self.assertTrue(context.context_conflicts({"account_type": "B2B"}, {"account_type": "B2C"}))
        self.assertEqual(context.context_conflicts({"account_type": "B2B"}, {}), [])

    def test_outcome_only_and_nonusable_sops_are_not_resolution_evidence(self):
        from falloutassist_next.quality import source_quality
        self.assertEqual(source_quality("ticket", {"step": "S", "error": "E"}, "Order Already Activated")[0], "low")
        for status in ("", "nonUsable", "Rework Required"):
            self.assertEqual(source_quality("doc", {"okf": {"source_table_status": status}}, "Update the insurance OLI ID in Salesforce")[0], "low")

    def test_human_adoption_is_usable_without_claiming_independent_downstream_verification(self):
        from falloutassist_next.plugins import _select_resolution_comment
        action = "Update the insurance OLI ID in Salesforce; Retry the failed step"
        comments = [{"id": "a", "created": "2026-10-27T10:00:00Z", "body": "=== FIX ===\n" + action + "\n=== END ===\nFA-SUGGESTION"},
                    {"id": "b", "created": "2026-10-27T11:00:00Z", "body": "Solution applied: " + action}]
        selected = _select_resolution_comment({"status": {"name": "Resolved"}}, comments, "Cancel", "14047")
        self.assertEqual(selected["repeats_automated_suggestion"], ["a"])
        self.assertEqual(selected["tier"], "high")
        self.assertEqual(selected["verification_state"], "DOCUMENTED_ACTION_ONLY")


class AggregateTests(unittest.TestCase):
    def test_distinct_counts_cancelled_exclusion_boundaries_and_incomplete_denominator(self):
        issues = [ticket(), ticket(), ticket("SAC-2", status="In Progress"), ticket("SAC-3", status="Cancelled"),
                  ticket("SAC-4", created=END.isoformat()), ticket("SAC-5", step="", error=""),
                  ticket("SAC-6", created=(END - timedelta(days=30)).isoformat())]
        result = reports.aggregate(map(fact, issues), END)
        self.assertEqual(result["total_tickets"], 4)
        self.assertEqual(result["incomplete_signature_tickets"], 1)
        self.assertEqual(result["patterns"][0]["count"], 3)
        self.assertEqual(result["patterns"][0]["percentage"], 75)

    def test_top10_ties_business_variants_and_previous_window(self):
        issues = [ticket(f"SAC-{i}", step=f"step {i}") for i in range(1, 13)]
        issues += [ticket("SAC-99", step="step 1", segment="B2B"),
                   ticket("SAC-100", step="step 1", created=(END - timedelta(days=45)).isoformat())]
        result = reports.aggregate(map(fact, issues), END)
        self.assertEqual(len(result["patterns"]), 10)
        first = result["patterns"][0]
        self.assertEqual(first["count"], 2)
        self.assertEqual(first["previous_count"], 1)
        self.assertEqual(sum(v["count"] for v in first["variants"]), first["count"])
        self.assertEqual(first["breakdowns"]["account_type"], {"B2C": 1, "B2B": 1})


class JobTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "reports.sqlite3"
        connect = storage.connect
        for item in (patch.object(storage, "database_backend", return_value="sqlite"),
                     patch.object(storage, "connect", side_effect=lambda: connect(path)),
                     patch.dict(os.environ, {"SESSION_SECRET": "isolated-report-tests"})):
            item.start()
            self.addCleanup(item.stop)
        storage.initialize()
        self.jira = Mock()
        self.jira._request.return_value = {"issues": [ticket()], "isLast": True}

    def test_complete_job_snapshots_and_read_only_investigation(self):
        queued = reports.submit(END)
        self.assertEqual(reports.submit(END)["id"], queued["id"])
        investigate = Mock(return_value={"tier": "high", "review_required": False, "source_keys": ["SAC-20"],
                                         "draft": {"steps": []}})
        result = reports.process_once(self.jira, investigate)
        self.assertEqual(result["status"], "complete")
        investigate.assert_called_once_with("SAC-1", "fallout_report", publish=False)
        self.assertEqual(len(reports.history()), 7)
        current = reports.report()
        self.assertEqual(current["total_tickets"], 1)
        self.assertEqual(current["patterns"][0]["variants"][0]["suggestion"]["status"], "supported_proposal")
        storage_report_sources = storage.all_document_keys()
        self.assertEqual(storage_report_sources, [])

    def test_checkpoint_resume_and_previous_complete_snapshot_is_retained(self):
        reports.submit(END)
        self.jira._request.side_effect = [{"issues": [ticket()], "nextPageToken": "page2"}, RuntimeError(), RuntimeError(), RuntimeError()]
        self.assertEqual(reports.process_once(self.jira)["status"], "retry_pending")
        self.assertEqual(reports.job()["cursor"], "page2")
        self.assertIsNone(reports.report())
        with storage.connect() as db:
            db.execute("UPDATE fallout_report_jobs SET next_attempt_at=''")
        self.jira._request.side_effect = None
        self.jira._request.return_value = {"issues": [ticket("SAC-2")], "isLast": True}
        investigate = Mock(return_value={"tier": "low", "review_required": True})
        reports.process_once(self.jira, investigate)
        self.assertEqual(self.jira._request.call_args.kwargs["params"]["nextPageToken"], "page2")
        self.assertEqual(reports.report()["total_tickets"], 2)

    def test_error_budget_stops_after_three_failed_passes(self):
        reports.submit(END)
        self.jira._request.side_effect = RuntimeError("unavailable")
        for _ in range(3):
            with storage.connect() as db:
                db.execute("UPDATE fallout_report_jobs SET next_attempt_at=''")
            reports.process_once(self.jira)
        self.assertEqual(self.jira._request.call_count, 9)
        self.assertEqual(reports.job()["status"], "failed")
        self.assertTrue(reports.process_once(self.jira)["idle"])

    def test_no_duplicate_refresh_and_lease_conflict(self):
        self.assertTrue(storage.claim_lease("fallout_report_submit", "other", 60))
        self.assertTrue(reports.submit(END)["busy"])

    def test_settings_validate_timezone_and_daily_time(self):
        for change in ({"fallout_report_time": "25:00"}, {"fallout_report_timezone": "Invalid/Zone"},
                       {"fallout_report_enabled": "yes"}):
            with self.assertRaises(ValueError):
                validated_settings({**DEFAULTS, **change})

    def test_daily_schedule_is_durable_across_worker_restarts(self):
        now = datetime(2026, 10, 28, 3, tzinfo=timezone.utc)
        with patch.object(reports, "process_once", return_value={"idle": True}), patch.object(reports, "submit") as submit:
            reports.scheduled_tick(now)
            submit.assert_called_once()

    def test_api_queues_without_running_jira_or_posting_comments(self):
        from fastapi.testclient import TestClient
        from falloutassist_next import web
        with TestClient(web.app) as client, patch.object(reports, "process_once") as process:
            self.assertEqual(client.post("/api/fallout-reports/refresh").status_code, 401)  # sign-in first
            csrf = sign_in(client)
            response = client.post("/api/fallout-reports/refresh", headers=csrf)
            self.assertEqual(response.status_code, 202, response.text)
            self.assertEqual(client.get(response.json()["status_url"]).status_code, 200)
            self.assertEqual(client.get("/api/fallout-reports").json()["report"], None)
            process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
