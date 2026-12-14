"""Core regressions: attribution, conditional fidelity and pointer traversal."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from falloutassist_next import plugins, quality, storage, ticket_graph, workflow

STEP, ERROR = "Dissolve a group", "33 | Subscriber is not a member of group"
ACTION = "Check the subscriber membership in Matrixx; If the subscriber is absent, complete the group step; Confirm step completion in Salesforce"


def source(key="SAC-1", body=ACTION):
    return {"key": key, "type": "ticket", "step": STEP, "error": ERROR, "comment": body}


class CoreParityTests(unittest.TestCase):
    def test_sac_900005_match_uses_the_error_observed_before_source_resolution(self):
        from falloutassist_next import fallout_context as context
        step = "Nokia IMSI Changeover PD DESIM"
        error = ("Provisioning rolled back due to error 36502- External error. MTAS Provisioning Error; "
                 "NE fault code: 4006. Reason: External Error, Private: The requested UserData does not exist. "
                 "Can't get MMTel User document. - [Processed by PG Node: prmiedapg01-3] in task GetMMTelSubscription")
        old = "Provisioning failed during rollback due to error 2001 FORMAT ERROR The XML format is not valid."
        body = "| Solution applied | Replace active sim with wearable is incorrect order -cancelled |"
        issue = {"key": "SAC-900001", "fields": {
            "created": "2026-10-27T20:11:47.510-0400", "resolutiondate": "2026-10-27T20:59:38.694-0400",
            "reporter": {"accountId": "bot", "displayName": "SAC BOT"}, "labels": ["STEP_item-1"],
            context.FIELDS["step"]: step, context.FIELDS["error"]: old,
            "comment": {"comments": [{"id": "5770923", "author": {"accountId": "bot"},
                "created": "2026-10-27T20:59:18.334-0400",
                "body": "Update from Salesforce:\nOrderStepId: item-1\nPR_Error_Description__c: " + error +
                        "\nLastModifiedDate: 2026-10-28T00:57:37.000+0000\nThis data was updated by the LCPR Order Fallout Tickets Bot."}]}}}
        current = error.replace("prmiedapg01-3", "prmiedapg01-2")
        self.assertFalse(quality.same_failure(step, current, {"step": step, "error": old}))
        _, observed_step, observed_error = plugins._query(issue)
        self.assertTrue(quality.same_failure(step, current, {"step": observed_step, "error": observed_error}))
        self.assertEqual(context.extract(issue)["origins"]["error"]["comment_id"], "5770923")
        self.assertEqual(quality.source_quality("ticket", {"step": step, "error": observed_error}, body)[0], "high")
        # The live comment renders each field as a bold list item; it must still be selected.
        comment = issue["fields"]["comment"]["comments"][0]
        comment["body"] = ("Update from Salesforce:\n- *OrderStepId*: item-1\n- *PR_Error_Description__c*: " + error +
                           "\n- *LastModifiedDate*: 2026-10-28T00:57:37.000+0000\n"
                           "This data was updated by the LCPR Order Fallout Tickets Bot.")
        self.assertEqual(context.extract(issue)["values"]["error"], error)
        self.assertEqual(context.extract(issue)["origins"]["error"]["comment_id"], "5770923")
        self.assertEqual(context.extract(issue)["values"]["error_code"], "36502")

    def test_keyword_nudge_does_not_outrank_a_documented_resolution(self):
        from falloutassist_next.domain_ranking import candidate_order
        terse = {"key": "SAC-OLD", "rank_score": 1.1471, "hybrid_adj": 0.0671,
                 "resolution_quality": -0.8, "updated_at": "2026-05-09"}
        documented = {"key": "SAC-NEW", "rank_score": 1.08, "hybrid_adj": 0.0,
                      "resolution_quality": 7.565, "updated_at": "2026-09-29"}
        weaker_match = {"key": "SAC-WEAK", "rank_score": 0.95, "hybrid_adj": 0.0,
                        "resolution_quality": 9.0, "updated_at": "2026-10-01"}
        ordered = sorted([terse, weaker_match, documented], key=candidate_order, reverse=True)
        self.assertEqual([item["key"] for item in ordered], ["SAC-NEW", "SAC-OLD", "SAC-WEAK"])

    def test_exact_error_outranks_a_neighbouring_error_with_matching_order_context(self):
        from falloutassist_next.domain_ranking import candidate_order, rank_candidate
        step, context = "(Suspend) Insurance details to Asurion", {"order_type": "Change", "order_reason": "Suspend"}
        settings = {"error_weight": 0.65, "order_match_weight": 0.05, "order_mismatch_penalty": 0.12}
        ranked = [rank_candidate({"key": key, "type": "ticket", "step": step, "error": error, **order},
                                 step, "mdn is mandatory and cannot be empty", context, settings)
                  for key, error, order in (
                      ("SAC-NEIGHBOUR", "Product Id is mandatory and cannot be empty", context),
                      ("SAC-EXACT", "mdn is mandatory and cannot be empty", {"order_type": "Add", "order_reason": "Add"}))]
        ordered = sorted(ranked, key=candidate_order, reverse=True)
        self.assertEqual([item["key"] for item in ordered], ["SAC-EXACT", "SAC-NEIGHBOUR"])

    def test_human_adoption_is_classified_before_ingestion_tier_is_chosen(self):
        comments = [{"id": "auto", "body": "FA-SUGGESTION\n=== FIX ===\n" + ACTION + "\n=== END ===",
                     "created": "2026-10-01T11:58:00Z"},
                    {"id": "human", "body": "|Solution applied|" + ACTION + "|",
                     "created": "2026-10-01T12:00:00Z", "author": {"accountId": "engineer"}}]
        result = plugins._select_resolution_comment({"status": {"name": "Resolved"},
            "assignee": {"accountId": "engineer"}, "resolutiondate": "2026-10-01T12:00:00Z"}, comments, STEP, ERROR)
        self.assertTrue(result["human_adopted_suggestion"])
        self.assertEqual(result["tier"], "high")
        self.assertIn("auto", result["repeats_automated_suggestion"])

    def test_short_assignee_retry_is_a_review_lead_not_an_approved_procedure(self):
        selected = plugins._select_resolution_comment({"assignee": {"accountId": "engineer"}},
            [{"id": "short", "body": "retried", "created": "2026-10-01T12:00:00Z",
              "author": {"accountId": "engineer"}}], STEP, ERROR)
        self.assertEqual(selected["tier"], "medium")

    def test_conditional_procedure_can_be_displayed_as_ordered_source_clauses(self):
        body = source()
        draft = {"steps": [{"source_key": "SAC-1", "text": clause, "source_excerpt": clause}
                           for clause in ACTION.split("; ")]}
        self.assertEqual(quality.draft_support_reasons([body], draft), [])
        draft["steps"][1]["text"] = "Complete the group step"
        self.assertTrue(quality.draft_support_reasons([body], draft))

    def test_missing_read_only_prerequisite_still_fails(self):
        clause = ACTION.split("; ")[1]
        draft = {"steps": [{"source_key": "SAC-1", "text": clause, "source_excerpt": clause}]}
        self.assertTrue(quality.draft_support_reasons([source()], draft))

    def test_assignee_comment_near_resolution_beats_newer_other_author(self):
        fields = {"assignee": {"accountId": "engineer"}, "status": {"name": "Resolved"},
                  "resolutiondate": "2026-10-01T12:00:00Z"}
        comments = [{"id": "actual", "author": {"accountId": "engineer"}, "created": "2026-10-01T11:59:00Z", "body": ACTION},
                    {"id": "later", "author": {"accountId": "lead"}, "created": "2026-10-01T12:05:00Z",
                     "body": "Delete the customer account in Salesforce"}]
        chosen = plugins._select_resolution_comment(fields, comments, STEP, ERROR)
        self.assertEqual(chosen["comment_id"], "actual")
        self.assertEqual(chosen["attribution"], "assignee")

    def test_changelog_resolver_is_used_when_assignee_has_no_resolution(self):
        fields = {"assignee": {"accountId": "absent"}, "status": {"name": "Resolved"}}
        event = {"histories": [{"created": "2026-10-01T12:00:00Z", "author": {"accountId": "resolver"},
                                 "items": [{"field": "status", "toString": "Resolved"}]}]}
        comments = [{"id": "actual", "author": {"accountId": "resolver"}, "created": "2026-10-01T11:59:00Z", "body": ACTION}]
        self.assertEqual(plugins._select_resolution_comment(fields, comments, STEP, ERROR, event)["attribution"], "resolver")

    def test_valid_source_draft_does_not_require_optional_supervisor_model(self):
        draft = {"steps": [{"source_key": "SAC-1", "text": ACTION, "source_excerpt": ACTION}]}
        state = {"draft": draft, "candidates": [source()], "specialist_findings": {}}
        with patch.object(workflow, "chat_model", side_effect=AssertionError("No rewrite required")):
            self.assertEqual(workflow._supervisor_impl(state)["draft"], draft)


class TicketGraphTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        connect = storage.connect
        for patcher in (patch.object(storage, "database_backend", return_value="sqlite"),
                        patch.object(storage, "connect", side_effect=lambda: connect(Path(temporary.name) / "graph.sqlite3"))):
            patcher.start()
            self.addCleanup(patcher.stop)
        ticket_graph._cached = None
        storage.initialize()

    def add(self, key, body=ACTION, tier="high", error=ERROR, status="Closed"):
        storage.upsert_document({"source_key": key, "source_type": "ticket", "summary": "Case", "step": STEP,
            "error": error, "body": body, "url": "https://jira.invalid/" + key, "content_hash": key,
            "issue_updated": "2026-10-01", "metadata": {"ticket_context": {"ticket_identity": {"status": status}}}}, tier, [])

    def test_pointer_only_node_can_lead_to_valid_resolution_in_both_directions(self):
        self.add("SAC-1", "Duplicate, refer to SAC-2", "low")
        self.add("SAC-2", error="Other failure")
        self.add("SAC-3", "Duplicate, refer to SAC-2", "medium", error="Different again")
        self.assertIn("SAC-2", {r["key"] for r in storage.graph_neighbors(["SAC-1"], {"SAC-1"})})
        reverse = storage.graph_neighbors(["SAC-2"], {"SAC-2"})
        self.assertIn("SAC-3", {r["key"] for r in reverse})
        self.assertNotIn("SAC-1", {r["key"] for r in reverse})

    def test_cancelled_and_excluded_sources_never_enter_graph_evidence(self):
        self.add("SAC-1")
        self.add("SAC-2", status="Cancelled")
        self.add("SAC-3")
        self.assertEqual(storage.graph_neighbors(["SAC-1"], {"SAC-1", "SAC-3"}), [])

    def test_canonical_signature_preserves_error_code_but_normalizes_instance_id(self):
        self.add("SAC-1", error="33 | Missing ExternalId=123456")
        self.add("SAC-2", error="33 | Missing ExternalId=987654")
        self.add("SAC-3", error="34 | Missing ExternalId=987654")
        self.assertEqual([r["key"] for r in storage.graph_neighbors(["SAC-1"], {"SAC-1"})], ["SAC-2"])


if __name__ == "__main__":
    unittest.main()
