"""Evidence-backed procedure synthesis: package roles, step validation and the full response path.

Fixtures are anonymized but keep the production formats (team resolution tables, Jira
custom fields, Salesforce order IDs). The model call is replaced; everything after it,
including the evidence gate, comment rendering and publication, is the real code.
"""

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import requests

from falloutassist_next import domain_ranking, fallout_context, procedure, quality, related_tickets, storage, workflow
from falloutassist_next.config import DEFAULTS
from falloutassist_next.jira_specialist import JiraSuggestionSpecialist, branch_agreement

STEP, ERROR = "Cancel Addon WITH PRORATION in Aria", "14047 | Invalid client plan instance identifier"
ADDON_NOTE = "|Cause|NA|\n|Solution applied|Verified in Aria the addon was absent and completed the step|\n|System modified|Aria|"
OLI_NOTE = "|Cause|Wrong OLI|\n|Solution applied|Updated the insurance OLI id in Salesforce, retried the step|\n|System modified|SF|"
CANCEL_NOTE = ("|Cause|Incorrect wearable replacement order raised by mistake|\n"
               "|Solution applied|Cancelled the order in Salesforce|\n|System modified|SF|")


def source(key="SAC-100", comment=ADDON_NOTE, **changes):
    return {"key": key, "type": "ticket", "step": STEP, "error": ERROR, "summary": "Addon cancel failed",
            "comment": comment, "score": .95, "retrieval_score": 1.0, "resolution_at": "2026-10-20T10:00:00+00:00",
            "url": "https://jira.example/browse/" + key, "retrieval_origins": ["local"], **changes}


def step(instruction, key, excerpt, kind="action", condition=""):
    return {"instruction": instruction, "kind": kind, "condition": condition,
            "source_refs": [{"source_id": key, "excerpt": excerpt}]}


def synthesis(*options, **extra):
    return {"summary": "Addon cancellation failed in Aria.", "why_relevant": ["SAC-100 failed at the same step."],
            "options": [{"label": label, "applies_when": when, "steps": steps} for label, when, steps in options],
            **extra}


ADDON_PROCEDURE = synthesis(("", "", [
    step("Verify whether the addon is absent in Aria.", "SAC-100", "Verified in Aria the addon was absent", "verification"),
    step("Complete the step.", "SAC-100", "completed the step", condition="The addon is absent in Aria")]))


def package(*candidates, related=None, issue=None):
    return procedure.build_package(issue or {"key": "SAC-900"}, list(candidates), related or {}, STEP, ERROR, {})


def validated(pkg, result):
    return procedure.assemble(pkg, result, procedure.validate(pkg, result), "validated")


class PackageTests(unittest.TestCase):
    def test_roles_keep_history_outcomes_and_related_work_apart(self):
        outcome = source("SAC-101", comment="|Solution applied|Order already activated|")
        bot = source("SAC-102", comment="Suggested workaround\nFA-LANGCHAIN-8012")
        pkg = package(source(), outcome, bot, source("SAC-900"),
                      related={"status": "success", "tickets": [{"key": "SAC-300", "status": "Open",
                                                                   "matched_on": ["order"]}]})
        roles = {row["id"]: row["role"] for row in pkg["sources"]}
        self.assertEqual(roles, {"SAC-100": "historical_corrective_action", "SAC-101": "reported_outcome"})
        self.assertEqual({row["source_id"] for row in pkg["excluded"]}, {"SAC-102", "SAC-900"})  # bot, self-match
        self.assertEqual(pkg["related"]["open"][0]["role"], "related_open_ticket")
        self.assertNotIn("SAC-300", roles)

    def test_same_ticket_from_local_and_rovo_is_one_source(self):
        pkg = package(source(), source(retrieval_origins=["rovo"]))
        self.assertEqual(len(pkg["sources"]), 1)
        self.assertEqual(pkg["sources"][0]["origins"], ["local", "rovo"])
        result = validated(pkg, ADDON_PROCEDURE)
        self.assertEqual(branch_agreement(result), "same_ticket_both_paths")

    def test_same_error_at_a_different_failed_step_is_labelled_not_matched(self):
        pkg = package(source(), source("SAC-103", step="Cancel Installment in Aria"))
        relations = {row["id"]: row["failure_relation"] for row in pkg["sources"]}
        self.assertEqual(relations, {"SAC-100": "same", "SAC-103": "different"})
        self.assertIn("failure_match=different", procedure._prompt(pkg))

    def test_clauses_separate_actions_from_outcomes(self):
        kinds = [row["kind"] for row in procedure.classify_clauses(
            "verfied in aria, n addon was preesent so complete dthe step\norder activated")]
        self.assertEqual(kinds[-1], "outcome")
        self.assertIn("action", kinds)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.pkg = package(source(), source("SAC-101", comment=OLI_NOTE))

    def check(self, *steps):
        return procedure.validate(self.pkg, synthesis(("", "", list(steps))))["options"][0]

    def test_faithful_past_tense_to_instruction_is_accepted(self):
        option = procedure.validate(self.pkg, ADDON_PROCEDURE)["options"][0]
        self.assertEqual(option["validation"], "validated", option["issues"])
        self.assertEqual(option["steps"][0]["kind"], "verification")
        self.assertEqual([risk["kind"] for risk in option["steps"][1]["risks"]], ["workflow_bypass"])

    def test_invented_checks_are_rejected(self):
        # A bare completion note is rated low and can never support a step; it is rated medium
        # here to show that even an eligible source cannot be padded with invented checks.
        pkg = package(source(comment="|Solution applied|Completed the step|", assessed_tier="medium"))
        option = procedure.validate(pkg, synthesis(("", "", [
            step("Check Aria and validate billing before continuing.", "SAC-100", "Completed the step", "verification"),
            step("Complete the step.", "SAC-100", "Completed the step")])))["options"][0]
        self.assertEqual(option["validation"], "rejected")
        self.assertIn("record no check", " ".join(option["issues"]))

    def test_retry_and_mark_complete_are_not_interchangeable(self):
        option = self.check(step("Mark the step complete.", "SAC-101", "retried the step"))
        self.assertIn("operation the sources do not record", " ".join(option["issues"]))
        option = self.check(step("Retry the step.", "SAC-100", "completed the step"))
        self.assertEqual(option["validation"], "rejected")

    def test_outcome_only_note_cannot_support_a_step(self):
        pkg = package(source(comment="|Solution applied|Order already activated|"))
        option = procedure.validate(pkg, synthesis(("", "", [
            step("Activate the order.", "SAC-100", "Order already activated")])))["options"][0]
        self.assertEqual(option["validation"], "rejected")
        self.assertIn("reported outcome", " ".join(option["issues"]))
        result = procedure.assemble(pkg, {}, {"options": [option]}, "validated")
        self.assertEqual(result["procedure_options"], [])
        self.assertEqual(result["historical_evidence"][0]["outcomes"], ["Order already activated"])

    def test_added_values_identifiers_scripts_negation_and_success_claims_are_rejected(self):
        cases = {
            "Update the insurance OLI id to 5550000004 in Salesforce.": "identifier",
            "Run SELECT Id FROM OrderItem and update the insurance OLI id in Salesforce.": "query",
            "Do not update the insurance OLI id in Salesforce.": "negation",
            "Update the insurance OLI id in Salesforce; this will fix the order.": "success",
        }
        for text, label in cases.items():
            with self.subTest(label=label):
                option = self.check(step(text, "SAC-101", "Updated the insurance OLI id in Salesforce"))
                self.assertEqual(option["validation"], "rejected", label)

    def test_changed_target_object_is_rejected_but_typos_may_be_corrected(self):
        self.assertEqual(self.check(step("Update the billing address in Matrixx.", "SAC-101",
                                         "Updated the insurance OLI id in Salesforce"))["validation"], "rejected")
        pkg = package(source(comment="|Solution applied|verfied in aria, n addon was preesent so complete dthe step|"))
        option = procedure.validate(pkg, synthesis(("", "", [
            step("Verify in Aria whether the addon is present.", "SAC-100", "verfied in aria, n addon was preesent",
                 "verification")])))["options"][0]
        self.assertEqual(option["validation"], "validated", option["issues"])

    def test_a_trailing_outcome_never_lends_its_verb_to_an_action(self):
        pkg = package(source(comment="|Solution applied|retried the failed step, Order Activated|"))
        kinds = [(row["text"], row["kind"]) for row in pkg["sources"][0]["clauses"]]
        self.assertEqual(kinds, [("retried the failed step", "action"), ("Order Activated", "outcome")])
        option = procedure.validate(pkg, synthesis(("", "", [
            step("Retry the step Order Activated.", "SAC-100", "retried the failed step, Order Activated")])))["options"][0]
        self.assertEqual(option["validation"], "rejected")
        option = procedure.validate(pkg, synthesis(("", "", [
            step("Retry the failed step.", "SAC-100", "retried the failed step")])))["options"][0]
        self.assertEqual(option["validation"], "validated", option["issues"])

    def test_negation_in_a_justification_does_not_block_its_action_but_a_negated_action_does(self):
        pkg = package(source(comment="|Solution applied|Plan expired, this step not required\nhence step skipped|"))
        option = procedure.validate(pkg, synthesis(("", "", [
            step("Skip the step.", "SAC-100", "hence step skipped", condition="The prepaid plan has expired")])))["options"][0]
        self.assertEqual(option["validation"], "validated", option["issues"])
        pkg = package(source(comment="|Solution applied|Do not retry the step; completed it manually|"))
        option = procedure.validate(pkg, synthesis(("", "", [
            step("Retry the step.", "SAC-100", "Do not retry the step")])))["options"][0]
        self.assertIn("drops a negation", " ".join(option["issues"]))

    def test_an_outcome_on_its_own_line_is_not_an_action(self):
        pkg = package(source(comment="|Solution applied|retried the failed step\nOrder Activated|"))
        option = procedure.validate(pkg, synthesis(("", "", [
            step("Retry the step Order Activated.", "SAC-100", "retried the failed step Order Activated")])))["options"][0]
        self.assertIn("operation the sources do not record: activate", " ".join(option["issues"]))

    def test_inapplicable_extra_citations_are_dropped_and_short_exact_quotes_count(self):
        pkg = package(source(comment="|Solution applied|Reprovision completed in nokia and retried|"),
                      source("SAC-103", step="Create Commercial Order Matrixx"))
        two = {**step("Retry the step.", "SAC-100", "retried"),
               "source_refs": [{"source_id": "SAC-100", "excerpt": "retried"},
                               {"source_id": "SAC-103", "excerpt": "Verified in Aria the addon was absent"}]}
        option = procedure.validate(pkg, synthesis(("", "", [two])))["options"][0]
        self.assertEqual(option["validation"], "validated", option["issues"])
        self.assertEqual([ref["source_id"] for ref in option["steps"][0]["source_refs"]], ["SAC-100"])
        self.assertIn("different step", option["steps"][0]["dropped_refs"][0])
        self.assertEqual(procedure.validate(pkg, synthesis(("", "", [step("Retry the step.", "SAC-100", "retr")])))
                         ["options"][0]["validation"], "rejected")

    def test_product_names_are_words_not_new_values(self):
        pkg = package(source(step="Order Delivery via BlueIQ", comment="|Solution applied|retried the order delivery via blueiq step|"),
                      issue={"key": "SAC-900"})
        option = procedure.validate(pkg, synthesis(("", "", [
            step("Retry the Order Delivery via BlueIQ step.", "SAC-100", "retried the order delivery via blueiq step")])))["options"][0]
        self.assertNotIn("adds a value", " ".join(option["issues"]))

    def test_sources_from_a_different_failure_cannot_support_steps(self):
        pkg = package(source(), source("SAC-103", step="Create Commercial Order Matrixx", comment=OLI_NOTE))
        option = procedure.validate(pkg, synthesis(("", "", [
            step("Retry the step.", "SAC-103", "retried the step")])))["options"][0]
        self.assertIn("different step or with a different error", " ".join(option["issues"]))

    def test_a_cancelled_tickets_diagnosis_is_never_confirmed_evidence(self):
        pkg = package(source(comment=OLI_NOTE, resolution_selection="cancelled_ticket_diagnosis"))
        result = validated(pkg, synthesis(("", "", [
            step("Update the insurance OLI id in Salesforce.", "SAC-100", "Updated the insurance OLI id in Salesforce")])))
        self.assertTrue(result["review_required"])
        self.assertFalse(result["relevant_history"][0]["confirmed"])
        self.assertIn("never confirmed", " ".join(result["warnings"]))
        self.assertTrue(result["rejected_options"] == [] and result["procedure_options"])

    def test_excerpt_must_exist_and_order_must_be_kept(self):
        self.assertIn("not present", " ".join(self.check(step("Retry the step.", "SAC-101", "retried it twice"))["issues"]))
        option = self.check(step("Retry the step.", "SAC-101", "retried the step"),
                            step("Update the insurance OLI id in Salesforce.", "SAC-101",
                                 "Updated the insurance OLI id in Salesforce"))
        self.assertIn("reorders", " ".join(option["issues"]))

    def test_conditional_cancellation_keeps_its_recorded_diagnosis(self):
        candidate = source(comment=CANCEL_NOTE)
        pkg = package(candidate)
        self.assertEqual(pkg["sources"][0]["evidence_class"], "conditional_action")
        result = validated(pkg, synthesis(("", "", [step("Cancel the order in Salesforce.", "SAC-100",
                                                         "Cancelled the order in Salesforce")])))
        first = result["procedure_options"][0]["steps"][0]
        self.assertEqual(first["condition"], "Confirm the order is incorrect before considering cancellation")
        self.assertEqual(first["risks"][0]["kind"], "destructive")
        self.assertTrue(result["review_required"])
        self.assertTrue(procedure.as_draft(result)["steps"][0]["text"].startswith("Only if confirm the order is incorrect"))

    def test_risk_is_classified_by_meaning_not_by_words_in_a_step_name(self):
        risks = quality.action_risks
        self.assertEqual([r["kind"] for r in risks("Retry the Cancel Installment in Aria step.")], ["destructive_step"])
        self.assertEqual([r["kind"] for r in risks("Retry the Nokia Delete Line step.")], ["destructive_step"])
        self.assertEqual([r["kind"] for r in risks("Update the device OLI in Salesforce.")], [])
        self.assertEqual([r["kind"] for r in risks("Mark the step as complete.")], ["workflow_bypass"])
        self.assertEqual([r["kind"] for r in risks("Cancel the order in Salesforce.")], ["destructive"])

    def test_equivalent_sources_form_one_option_and_differing_ones_stay_separate(self):
        twin = source("SAC-102", comment=ADDON_NOTE)
        pkg = package(source(), twin)
        both = synthesis(("", "", [
            {**step("Verify whether the addon is absent in Aria.", "SAC-100", "Verified in Aria the addon was absent",
                    "verification"), "source_refs": [
                {"source_id": "SAC-100", "excerpt": "Verified in Aria the addon was absent"},
                {"source_id": "SAC-102", "excerpt": "Verified in Aria the addon was absent"}]}]))
        result = validated(pkg, both)
        self.assertEqual(result["procedure_options"][0]["source_ids"], ["SAC-100", "SAC-102"])
        pkg = package(source(), source("SAC-101", comment=OLI_NOTE, retrieval_origins=["rovo"]))
        result = validated(pkg, synthesis(
            ("Addon absent", "the addon is absent in Aria", ADDON_PROCEDURE["options"][0]["steps"]),
            ("Wrong OLI", "the insurance OLI id is wrong", [
                step("Update the insurance OLI id in Salesforce.", "SAC-101", "Updated the insurance OLI id in Salesforce"),
                step("Retry the step.", "SAC-101", "retried the step")])))
        self.assertEqual([option["id"] for option in result["procedure_options"]], ["A", "B"])
        self.assertEqual(branch_agreement(result), "alternatives")
        self.assertTrue(result["review_required"])

    def test_model_failure_is_raised_and_specialist_never_copies(self):
        with patch.object(procedure, "_invoke_model", side_effect=TimeoutError()), self.assertRaises(TimeoutError):
            JiraSuggestionSpecialist().invoke({"package": self.pkg, "temperature": 0, "timeout": 1, "use_cache": False})
        result = procedure.evidence_only(self.pkg, "timeout")
        self.assertEqual(result["procedure_options"], [])
        self.assertEqual(result["validation_status"], "not_validated")
        self.assertTrue(result["review_required"])

    def test_cache_key_ignores_related_work_but_changes_with_evidence(self):
        with patch.object(procedure, "_invoke_model", return_value=ADDON_PROCEDURE) as model:
            procedure.synthesize(package(source(), related={"tickets": [{"key": "SAC-1"}]}), 0, 5)
            procedure.synthesize(package(source(), related={"tickets": [{"key": "SAC-2"}]}), 0, 5)
            self.assertEqual(model.call_count, 1)  # Order-specific related work is not in the cached input.
            procedure.synthesize(package(source(comment=OLI_NOTE)), 0, 5)
            self.assertEqual(model.call_count, 2)


class ClassifierRegressionTests(unittest.TestCase):
    def test_skip_is_a_recorded_action_and_removal_states_are_outcomes(self):
        meta = {"step": STEP, "error": ERROR}
        self.assertNotEqual(quality.source_quality("ticket", meta, "|Solution applied|This step is not required for expired plans, hence the step was skipped|")[0], "low")
        self.assertEqual(quality.evidence_class("ticket", meta, "|Solution applied|order deleted already|")["evidence_class"], "outcome_only")
        self.assertEqual(quality.evidence_class("ticket", meta, "|Solution applied|Deleted the stale device record in Matrixx|")["evidence_class"], "actionable")
        # A deletion recorded with its diagnosis stays conditional on that diagnosis.
        self.assertEqual(quality.evidence_class("ticket", meta, "|Solution applied|Deleted the duplicate order in Salesforce|")["evidence_class"], "conditional_action")

    def test_a_different_customer_segment_is_ranked_lower_not_dropped(self):
        settings = dict(DEFAULTS)
        same = domain_ranking.rank_candidate(source(account_type="B2B"), STEP, ERROR, {"account_type": "B2B"}, settings)
        other = domain_ranking.rank_candidate(source(account_type="B2C"), STEP, ERROR, {"account_type": "B2B"}, settings)
        self.assertIsNotNone(other)
        self.assertEqual(other["context_difference"], ["account_type"])
        self.assertLess(other["rank_score"], same["rank_score"])
        self.assertIsNone(domain_ranking.rank_candidate(source(billing_type="Prepaid"), STEP, ERROR,
                                                        {"billing_type": "Postpaid"}, settings))


def jira_issue(key, status="In Progress", category="indeterminate", updated=None, **fields):
    base = {"status": {"name": status, "statusCategory": {"key": category}}, "customfield_10860": "55500000005",
            "customfield_13566": "100001-200001", "customfield_18164": "801000000000001AAA",
            "customfield_17930": STEP, "updated": updated or datetime.now(timezone.utc).isoformat()}
    base.update(fields)
    return {"key": key, "fields": base}


class RelatedWorkTests(unittest.TestCase):
    def setUp(self):
        self.jira = Mock()
        self.jira.base_url.return_value = "https://jira.example"
        self.jira.recent_comments.return_value = []
        self.current = {"key": "SAC-900", "ticket_context": fallout_context.extract(jira_issue("SAC-900"))}

    def lookup(self, open_rows, history_rows=(), **options):
        self.jira._search.side_effect = [list(open_rows), list(history_rows)]
        return related_tickets.lookup(self.jira, self.current, 5, **options)

    def test_same_order_open_ticket_is_context_with_an_attributed_observation(self):
        now = datetime.now(timezone.utc)
        self.jira.recent_comments.return_value = [
            {"id": "11", "created": (now - timedelta(days=1)).isoformat(), "author": {"displayName": "Engineer A",
             "accountId": "a"}, "body": "Raised to Aria; waiting for the plan instance to be recreated."},
            {"id": "12", "created": now.isoformat(), "author": {"displayName": "SAC Bot"}, "body": "Update from Salesforce"}]
        result = self.lookup([jira_issue("SAC-901")])
        ticket = result["tickets"][0]
        self.assertEqual(ticket["relationship"], "same_order")
        self.assertTrue(ticket["same_failed_step"])
        self.assertEqual(ticket["observation"]["comment_id"], "11")  # The bot comment is not an observation.
        lines = "\n".join(workflow._related_lines(result))
        self.assertIn("Related work on this order/service", lines)
        self.assertIn("Engineer A", lines)
        self.assertIn("does not establish a common root cause", lines)
        self.assertNotIn("blocks", lines)

    def test_same_msisdn_with_a_different_order_is_labelled_weaker(self):
        result = self.lookup([jira_issue("SAC-902", customfield_18164="801000000000002BBB", customfield_13566=None)])
        ticket = result["tickets"][0]
        self.assertEqual(ticket["relationship"], "same_service")
        self.assertEqual(ticket["differs_on"], ["order"])
        self.assertIn("different Salesforce order", ticket["relationship_label"])

    def test_account_only_match_gets_no_comment_download(self):
        result = self.lookup([jira_issue("SAC-903", customfield_10860=None, customfield_18164=None)])
        self.assertEqual(result["tickets"][0]["relationship"], "same_account")
        self.jira.recent_comments.assert_not_called()

    def test_old_service_match_and_superseded_comment_are_flagged(self):
        old = (datetime.now(timezone.utc) - timedelta(days=500)).isoformat()
        result = self.lookup([], [jira_issue("SAC-904", "Resolved", "done", updated=old, customfield_18164=None,
                                             customfield_13566=None)], identity_max_age_days=365)
        self.assertTrue(result["history"][0]["may_be_stale"])
        self.jira.recent_comments.return_value = [{"id": "1", "author": {"displayName": "Engineer B"},
            "created": (datetime.now(timezone.utc) - timedelta(days=20)).isoformat(), "body": "Retried, still failing"}]
        result = self.lookup([jira_issue("SAC-905")])
        self.assertTrue(result["tickets"][0]["observation"]["may_be_superseded"])

    def test_cancelled_tickets_are_separate_and_partial_failure_is_reported(self):
        response = requests.Response()
        response.status_code = 403
        self.jira._search.side_effect = [[jira_issue("SAC-906")], requests.HTTPError(response=response)]
        result = related_tickets.lookup(self.jira, self.current, 5)
        self.assertEqual(result["status"], "partial")
        lines = "\n".join(workflow._related_lines(result))
        self.assertIn("could not complete for every group", lines)
        self.assertIn("not evidence that no other ticket exists", lines)
        result = self.lookup([], [jira_issue("SAC-907", "Cancelled", "done")])
        self.assertEqual([row["key"] for row in result["cancelled"]], ["SAC-907"])
        self.assertEqual(result["history"], [])

    def test_conflicting_identifiers_are_not_used(self):
        conflicted = fallout_context.extract(jira_issue("SAC-900", description="MSISDN: 55500000006"))
        self.jira._search.side_effect = [[], []]
        related_tickets.lookup(self.jira, {"key": "SAC-900", "ticket_context": conflicted}, 5)
        self.assertNotIn("55500000005", self.jira._search.call_args_list[0].args[0])


class ResponsePathTests(unittest.TestCase):
    """The compiled graph with the real specialist, validator, gate, renderer and publisher."""

    def setUp(self):
        procedure._CACHE.clear()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        original_connect = storage.connect
        for target in (patch.object(storage, "database_backend", return_value="sqlite"),
                       patch.object(storage, "connect", side_effect=lambda: original_connect(Path(temporary.name) / "t.sqlite3"))):
            target.start()
            self.addCleanup(target.stop)
        storage.initialize()
        self.jira = Mock()
        context = {"values": {"step": STEP, "error": ERROR}, "unknown_fields": [], "conflicts": []}
        self.jira.issue.return_value = ({}, {"key": "SAC-900", "updated": "2026-10-31",
            "query_text": f"Summary: Addon failed\nFailed Step: {STEP}\nError: {ERROR}", "ticket_context": context})
        self.jira.approved_rule.return_value = None
        self.candidates = [source(), source("SAC-900")]
        self.jira.search_local_history.side_effect = lambda *args, **kwargs: {
            "candidates": list(self.candidates), "query_step": STEP, "query_error": ERROR, "backend": "local"}
        self.jira.search_rovo_candidates.return_value = {"candidates": [], "status": "success"}
        self.jira.existing_comment.return_value = None
        self.jira.publish_comment.return_value = "comment-1"
        self.jira._search.return_value = []
        self.jira.base_url.return_value = "https://jira.example"
        rerank = Mock(side_effect=lambda query, candidates, *args: (
            {c["key"]: {"llm_score": .95, "llm_reason": "Relevant"} for c in candidates}, None))
        self.model = Mock(return_value=ADDON_PROCEDURE)
        for target in (patch.object(workflow, "_jira", return_value=self.jira),
                       patch.object(workflow, "config_value", return_value="rovo"),
                       patch.object(workflow.specialist_registry, "catalog", return_value=[{"name": "jira", "configured": True}]),
                       patch.object(workflow, "rerank_candidates", rerank),
                       patch.object(procedure, "_invoke_model", self.model),
                       patch.object(workflow, "feedback_secret", return_value="isolated-test-key")):
            target.start()
            self.addCleanup(target.stop)

    def run_case(self, publish=False, **settings):
        state = {"id": uuid4().hex, "issue_key": "SAC-900", "actor": "tester", "publish_requested": publish,
                 "local_only": True, "settings": {**DEFAULTS, "publish_enabled": publish, "dry_run": not publish,
                                                  "public_base_url": "https://falloutassist.example", **settings}}
        return workflow.GRAPH.invoke(state, config={"recursion_limit": 40})

    def test_suggested_procedure_is_the_same_in_draft_procedure_and_comment(self):
        result = self.run_case()
        found = result["procedure"]
        self.assertEqual(found["validation_status"], "validated")
        instructions = [step["instruction"] for step in found["procedure_options"][0]["steps"]]
        body = result["comment_body"]
        top, evidence = body.split("h4. 🔎 Evidence and checks")
        self.assertIn("1. Verify whether the addon is absent in Aria.\n"
                      "2. Only if the addon is absent in Aria: complete the step.\n=== END ===", top)
        self.assertIn("{panel:title=🧩 Where each step comes from|", evidence)
        self.assertIn("# Verify whether the addon is absent in Aria. _(source: SAC-100)_", evidence)
        self.assertEqual([step["text"] for step in result["draft"]["steps"]],
                         [instructions[0], "Only if the addon is absent in Aria: " + instructions[1]])
        self.assertIn("completes a step without running it", body)  # Risk by meaning, not "destructive".
        self.assertNotIn("|Solution applied|", body)
        self.assertNotIn("Verified in Aria the addon was absent and completed the step", top)
        self.assertEqual(result["status"], "preview")
        self.jira.publish_comment.assert_not_called()  # No publication from a preview.
        self.assertNotIn("SAC-900", [row["source_id"] for row in found["relevant_history"]])  # No self-match.

    def test_synthesis_timeout_keeps_labelled_history_and_never_shows_steps(self):
        self.model.side_effect = TimeoutError()
        result = self.run_case(publish=True)
        body = result["comment_body"]
        self.assertEqual(result["draft"]["steps"], [])
        self.assertIn("Historical evidence — procedure not validated", body)
        self.assertIn("AI synthesis or validation timed out", body)
        self.assertNotIn("=== FIX ===", body)
        self.assertTrue(result["review_required"])
        self.assertEqual(result["assessment"]["outcome"], "validation_incomplete")

    def test_rejected_synthesis_is_not_shown_as_a_fix(self):
        self.model.return_value = synthesis(("", "", [step("Delete the customer account.", "SAC-100", "completed the step")]))
        result = self.run_case()
        self.assertEqual(result["draft"]["steps"], [])
        self.assertNotIn("Delete the customer account", result["comment_body"])
        self.assertIn("did not pass source validation", result["comment_body"])

    def test_differing_procedures_are_alternatives_under_review(self):
        self.candidates = [source(), source("SAC-101", comment=OLI_NOTE)]
        self.model.return_value = synthesis(
            ("Addon absent", "the addon is absent in Aria", ADDON_PROCEDURE["options"][0]["steps"]),
            ("Wrong OLI", "the insurance OLI id is wrong", [
                step("Update the insurance OLI id in Salesforce.", "SAC-101", "Updated the insurance OLI id in Salesforce")]))
        result = self.run_case()
        self.assertNotEqual(result["tier"], "high")
        self.assertTrue(result["review_required"])
        self.assertIn("*Option A — Addon absent*", result["comment_body"])
        self.assertIn("*Option B — Wrong OLI*", result["comment_body"])
        top = result["comment_body"].split("h4. 🔎 Evidence and checks")[0]
        self.assertNotIn("Update the insurance OLI id", top)      # one fix on top, never a mix
        self.assertIn("applies when the addon is absent in Aria", top)

    def test_related_open_ticket_appears_as_context_not_as_a_source(self):
        self.jira.issue.return_value[1]["ticket_context"]["identifiers"] = {
            "values": {"order": "801000000000001AAA"}, "conflicts": []}
        self.jira._search.side_effect = [[jira_issue("SAC-950")], []]
        self.jira.recent_comments.return_value = []
        result = self.run_case()
        self.assertEqual(result["procedure"]["related"]["open"][0]["key"], "SAC-950")
        self.assertIn("Related work on this order/service", result["comment_body"])
        self.assertNotIn("SAC-950", [row["source_id"] for row in result["procedure"]["relevant_history"]])
        self.assertIsNotNone(workflow._latency(result)["related_lookup"])

    def test_related_only_evidence_is_a_conditional_lead_not_no_fix(self):
        # Only a different-order-reason precedent exists: shown as a conditional lead for review.
        self.candidates = [source(order_reason="Expired Plan")]
        self.jira.issue.return_value[1]["query_text"] += "\nOrder Reason: Port Out"
        result = self.run_case()
        self.assertEqual(result["procedure"]["relevant_history"][0]["failure_relation"], "related")
        self.assertEqual(result["tier"], "medium")
        self.assertTrue(result["review_required"])
        self.assertEqual(result["assessment"]["outcome"], "conditional_suggestion")
        self.assertIn("related failure or context", result["comment_body"])
        self.assertNotIn("No reliable workaround", result["comment_body"])
        self.assertNotIn("depended on its diagnosis", result["comment_body"])  # The reason here is the context.

    def test_model_conditions_starting_with_if_read_naturally(self):
        self.model.return_value = synthesis(("", "", [
            ADDON_PROCEDURE["options"][0]["steps"][0],
            step("Complete the step.", "SAC-100", "completed the step", condition="If the addon is absent in Aria.")]))
        body = self.run_case()["comment_body"]
        self.assertIn("# Only if the addon is absent in Aria: complete the step.", body)
        self.assertNotIn("if if", body.casefold())

    def test_timeout_never_overwrites_an_earlier_evidence_backed_comment(self):
        storage.save_publication("SAC-900", "comment-0", "2026-10-31", "hash", "settings", "high", "inv-0", "tester",
                                 "jira_published")
        self.jira.existing_comment.return_value = {"id": "comment-0", "body": "earlier suggestion"}
        self.model.side_effect = TimeoutError()
        # The ticket changed since that comment; a timeout still says nothing about it.
        self.assertEqual([self.run_case(publish=True)["status"] for _ in range(4)],
                         ["deferred", "deferred", "deferred", "unchanged"])
        self.jira.publish_comment.assert_not_called()

    def test_technical_failure_is_tried_again_before_it_is_posted(self):
        self.model.side_effect = TimeoutError()
        self.assertEqual([self.run_case(publish=True)["status"] for _ in range(2)], ["deferred", "deferred"])
        self.jira.publish_comment.assert_not_called()
        self.model.side_effect = None
        self.assertEqual(self.run_case(publish=True)["status"], "published")
        self.assertEqual(storage.get_state("technical_retries:SAC-900"), "0")      # the count starts again

    def test_lasting_technical_failure_is_reported_on_a_ticket_without_a_comment(self):
        self.model.side_effect = TimeoutError()
        self.assertEqual([self.run_case(publish=True)["status"] for _ in range(4)][-1], "published")
        self.jira.publish_comment.assert_called_once()


if __name__ == "__main__":
    unittest.main()
