"""Evidence classes, error signatures, procedure agreement, degraded results and recall limits."""
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from falloutassist_next import (execution, fallout_context, history, quality, reranker, retrieval_routing,
                                storage, workflow)
from falloutassist_next.config import DEFAULTS, budget_plan, validated_settings
from falloutassist_next.domain_ranking import error_similarity
from falloutassist_next.signatures import error_signature, extract_error_code, signature_conflicts

try:  # discovered with -s tests, or run as tests.<module>
    import test_routing
except ImportError:
    from tests import test_routing

NOKIA = ("Provisioning rolled back due to error 36502- External error. MTAS Provisioning Error; "
         "NE fault code: 4006. Reason: External Error, Private: The requested UserData does not exist. "
         "Can't get MMTel User document. - [Processed by PG Node: prmiedapg01-3] in task GetMMTelSubscription")
WEARABLE = ("|Cause|Replace active sim with wearable is incorrect order|\n"
            "|Solution applied|Replace active sim with wearable is incorrect order -cancelled|")


class EvidenceClassTests(unittest.TestCase):
    def kind(self, solution, **meta):
        return quality.evidence_class("ticket", {"step": "s", "error": "e", **meta},
                                      f"|Solution applied|{solution}|")

    def test_examples_from_the_audit(self):
        self.assertEqual(self.kind("Order already activated")["evidence_class"], "outcome_only")
        self.assertEqual(self.kind("Order was already cancelled in Salesforce")["evidence_class"], "outcome_only")
        self.assertEqual(self.kind("NA order cancelled")["evidence_class"], "outcome_only")
        wearable = quality.evidence_class("ticket", {}, WEARABLE)
        self.assertEqual(wearable["evidence_class"], "conditional_action")
        self.assertEqual(wearable["conditions"], ["Confirm the order is incorrect before considering cancellation"])
        self.assertEqual(self.kind("Updated insurance OLI ID, then retried the step")["evidence_class"], "actionable")
        self.assertEqual(self.kind("Updated insurance OLI ID, then retried the step",
                                   human_adopted_suggestion=True)["evidence_class"], "human_adopted")
        self.assertEqual(quality.evidence_class("ticket", {}, "FA-SUGGESTION\n=== FIX ===\nRetry\n=== END ===")
                         ["evidence_class"], "generated")

    def test_outcome_only_notes_are_low_quality_and_actions_are_not(self):
        for note in ("Order already activated", "Order was already cancelled in Salesforce", "NA order cancelled"):
            self.assertEqual(quality.source_quality("ticket", {"step": "s", "error": "e"},
                                                    f"|Solution applied|{note}|")[0], "low", note)
        self.assertNotEqual(quality.source_quality("ticket", {"step": "s", "error": "e"},
                                                   "|Solution applied|Updated insurance OLI ID, then retried the step|")[0],
                            "low")

    def test_length_or_status_cannot_outrank_a_short_corrective_action(self):
        table = "|Cause|Order status mismatch between systems after migration|\n" + \
                "|Solution applied|Order already activated|\n" + "|Notes|" + "context " * 200 + "|"
        long_outcome = {"comment": table, "evidence_class": "outcome_only"}
        short_action = {"comment": "Update the OLI ID then retry the step", "evidence_class": "actionable"}
        self.assertLess(quality.resolution_quality(long_outcome), quality.resolution_quality(short_action))


class StaleQualityRetrievalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        connect = storage.connect
        for target in (patch.object(storage, "database_backend", return_value="sqlite"),
                       patch.object(storage, "connect", side_effect=lambda: connect(Path(temporary.name) / "t.sqlite3"))):
            target.start()
            self.addCleanup(target.stop)
        storage.initialize()

    def add(self, key, body, tier):
        storage.upsert_document({"source_key": key, "source_type": "ticket", "summary": "Case", "step": "Cancel addon",
                                 "error": "14047 | Invalid plan", "body": body, "url": "https://jira.invalid/" + key,
                                 "content_hash": key, "issue_updated": "2026-10-01", "metadata": {}}, tier, [])

    def test_stale_outcome_only_record_is_observed_context_not_a_top_k_candidate(self):
        # Stored as high under an older policy; the current policy says outcome only.
        self.add("SAC-1", "|Solution applied|Order was already cancelled in Salesforce|", "high")
        self.add("SAC-2", "|Solution applied|Update the plan identifier and retry the failed step|", "medium")
        result = history.HistoryIndex().search("Failed Step: Cancel addon\nError: 14047 | Invalid plan", 1, .7,
                                               set(), keyword_only=True)
        self.assertEqual([c["key"] for c in result["candidates"]], ["SAC-2"])
        self.assertEqual([c["key"] for c in result["observed_context"]], ["SAC-1"])
        self.assertEqual(result["observed_context"][0]["evidence_class"], "outcome_only")


class SignatureTests(unittest.TestCase):
    def test_nokia_signature_parts(self):
        signature = error_signature(NOKIA)
        self.assertEqual((signature["primary_code"], signature["fault_code"], signature["task"]),
                         ("36502", "4006", "GetMMTelSubscription"))
        self.assertNotIn("prmiedapg01", signature["normalized"])

    def test_identifiers_and_years_are_not_error_codes(self):
        for text in ("Order 801XX0000000000001 failed for MSISDN 55500000002 in 2026",
                     "2026-10-27 provisioning failed for account 0014X00002AbCdEQAZ",
                     "Customer 5550000003 could not be updated"):
            self.assertEqual(extract_error_code(text), "", text)

    def test_processing_node_is_normalized_but_task_and_fault_code_are_not(self):
        other_node = NOKIA.replace("prmiedapg01-3", "prmiedapg01-2")
        self.assertEqual(error_similarity(NOKIA, other_node), (1.0, False))
        step = "Nokia IMSI Changeover PD DESIM"
        self.assertTrue(quality.same_failure(step, NOKIA, {"step": step, "error": other_node}))
        other_task = NOKIA.replace("GetMMTelSubscription", "CreateSetCombinedMMTelSubscription")
        self.assertEqual(signature_conflicts(NOKIA, other_task),
                         ["Different failed task: GetMMTelSubscription vs CreateSetCombinedMMTelSubscription"])
        self.assertFalse(quality.same_failure(step, NOKIA, {"step": step, "error": other_task}))
        self.assertLess(error_similarity(NOKIA, other_task)[0], 0.5)
        other_fault = NOKIA.replace("4006", "4012")
        self.assertFalse(quality.same_failure(step, NOKIA, {"step": step, "error": other_fault}))

    def test_real_bot_field_formats_are_read(self):
        formats = {
            "plain": "PR_Error_Description__c: {}",
            "bullet bold": "- *PR_Error_Description__c*: {}",
            "wiki bold": "* {{*}}PR_Error_Description__c:{{*}} {}",
            "numbered": "1. PR_Error_Description__c: {}",
            "table": "| PR_Error_Description__c | {} |",
        }
        for name, line in formats.items():
            with self.subTest(name):
                self.assertEqual(fallout_context.labelled(line.format(NOKIA), ("PR_Error_Description__c",)), NOKIA)
        adf = {"type": "doc", "content": [{"type": "bulletList", "content": [{"type": "listItem", "content": [
            {"type": "paragraph", "content": [{"type": "text", "text": "PR_Error_Description__c", "marks": [{"type": "strong"}]},
                                              {"type": "text", "text": ": " + NOKIA}]}]}]}]}
        self.assertEqual(fallout_context.labelled(fallout_context.text(adf), ("PR_Error_Description__c",)), NOKIA)

    def test_context_records_the_signature_with_provenance(self):
        issue = {"key": "SAC-1", "fields": {fallout_context.FIELDS["error"]: NOKIA, "summary": ""}}
        context = fallout_context.extract(issue)
        self.assertEqual(context["schema_version"], fallout_context.VERSION)
        self.assertEqual(context["error_signature"]["fault_code"], "4006")
        self.assertEqual(context["origins"]["error"]["kind"], "jira_field")


def eligible(key, comment, **extra):
    return {"key": key, "type": "ticket", "step": "Suspend insurance", "error": "HTTP 409: account exists",
            "comment": comment, "url": "https://jira.example/browse/" + key, "relevance_verified": True,
            "llm_score": .95, **extra}


class ProcedureAgreementTests(unittest.TestCase):
    def relation(self, left, right):
        identity = lambda text: quality.procedure_identity({"comment": text})
        return quality.procedure_relationship(identity(left), identity(right))

    def test_relationships(self):
        self.assertEqual(self.relation("Updated the enrollment ID in Salesforce; Retried the failed step",
                                       "Update the enrollment ID in Salesforce. Retry the failed step"), "equivalent")
        self.assertEqual(self.relation("Update the enrollment ID in Salesforce",
                                       "Check the account status in Aria; Update the enrollment ID in Salesforce"),
                         "compatible_extra_detail")
        self.assertEqual(self.relation("Retry the failed step", "Mark the failed step complete"), "alternative")
        self.assertEqual(self.relation("Verify the cancellation in Aria", "Cancel the order in Aria"), "alternative")
        self.assertEqual(self.relation("Do not retry the failed step", "Retry the failed step"), "contradictory")

    def assess(self, *candidates):
        settings = {**DEFAULTS, "routing_min_sources": 1}
        return quality.assess_routing_evidence(list(candidates), "Suspend insurance", "HTTP 409: account exists",
                                               {}, settings)

    def test_extra_prerequisite_is_agreement_and_the_complete_procedure_is_the_reference(self):
        result = self.assess(eligible("SAC-1", "Update the enrollment ID in Salesforce; Retry the failed step"),
                             eligible("SAC-2", "Check the account status in Aria; Update the enrollment ID in "
                                               "Salesforce; Retry the failed step"))
        self.assertTrue(result["sufficient"])
        self.assertEqual((result["procedure_agreement"], result["reference_source"]),
                         ("compatible_extra_detail", "SAC-2"))

    def test_different_procedures_are_labelled_options_not_merged(self):
        result = self.assess(eligible("SAC-1", "Update the enrollment ID in Salesforce; Retry the failed step"),
                             eligible("SAC-2", "Reset the insurance account status in Salesforce; Retry the failed step"))
        self.assertFalse(result["sufficient"])
        self.assertEqual(result["procedure_agreement"], "alternatives")
        self.assertEqual([option["source_keys"] for option in result["procedure_options"]], [["SAC-1"], ["SAC-2"]])
        self.assertEqual(result["procedure_options"][1]["first_action"], "Reset the insurance account status in Salesforce")

    def test_repeated_procedure_cannot_take_every_slot(self):
        same = [eligible(f"SAC-{n}", "Update the enrollment ID in Salesforce") for n in range(4)]
        other = eligible("SAC-9", "Reset the insurance account status in Salesforce")
        kept = quality.distinct_procedures([*same, other], 3)
        self.assertEqual([c["key"] for c in kept], ["SAC-0", "SAC-1", "SAC-9"])
        self.assertEqual(kept[0]["same_procedure_sources"], ["SAC-2", "SAC-3"])


class FusionAndSettingsTests(unittest.TestCase):
    def test_mcp_results_cannot_push_every_local_candidate_out(self):
        local = [{"key": f"L-{n}", "score": .9} for n in range(4)]
        remote = {"candidates": [{"key": f"R-{n}", "rovo_rank": n + 1} for n in range(10)]}
        merged = retrieval_routing.merge(local, remote, 6)
        self.assertEqual(len(merged), 6)
        self.assertGreaterEqual(sum(row["key"].startswith("L-") for row in merged), 3)
        self.assertEqual(len({row["key"] for row in merged}), 6)

    def test_legacy_local_timeout_is_accepted_but_not_the_applied_limit(self):
        result = validated_settings({"local_retrieval_timeout_seconds": 10})
        self.assertEqual(result["local_search_timeout_seconds"], 0)

    def test_saved_settings_without_a_shortlist_stay_valid(self):
        saved = {"retrieval_top_k": 10, "rerank_pool_k": 10, "jira_review_top_k": 5,
                 "local_retrieval_timeout_seconds": 10, "routing_rerank_timeout_seconds": 10,
                 "investigation_timeout_seconds": 90}
        self.assertEqual(validated_settings(saved)["rerank_shortlist_k"], 10)

    def test_production_saved_budget_stays_valid(self):
        saved = {"investigation_timeout_seconds": 90, "routing_rerank_timeout_seconds": 10,
                 "rovo_retrieval_budget_seconds": 8, "rovo_mcp_always_search": True,
                 "local_retrieval_timeout_seconds": 10, "retrieval_top_k": 10, "rerank_pool_k": 10}
        plan = budget_plan(validated_settings(saved))
        self.assertEqual((plan["required_seconds"], plan["local_search_seconds"]), (78, 52))

    def test_local_first_mode_must_budget_two_relevance_passes(self):
        profile = {"local_search_timeout_seconds": 50, "routing_rerank_timeout_seconds": 25,
                   "rovo_retrieval_budget_seconds": 8, "investigation_timeout_seconds": 150}
        self.assertEqual(budget_plan(validated_settings({**profile, "rovo_mcp_always_search": True}))
                         ["draft_seconds_left"], 67)
        self.assertEqual(budget_plan(validated_settings({**profile, "rovo_mcp_always_search": False}))
                         ["draft_seconds_left"], 42)
        with self.assertRaisesRegex(ValueError, "2 relevance pass"):
            validated_settings({**profile, "rovo_mcp_always_search": False, "investigation_timeout_seconds": 120})

    def test_total_budget_must_cover_its_stages(self):
        with self.assertRaisesRegex(ValueError, "investigation_timeout_seconds"):
            validated_settings({"local_search_timeout_seconds": 60, "routing_rerank_timeout_seconds": 60,
                                "investigation_timeout_seconds": 120})


class RerankerBudgetTests(unittest.TestCase):
    def run_scores(self, responses, seconds_left):
        model = Mock()
        model.with_structured_output.return_value.invoke.side_effect = responses
        candidates = [{"key": "SAC-1", "comment": "a"}, {"key": "SAC-2", "comment": "b"}]
        token = execution.deadline_context.set(time.monotonic() + seconds_left)
        try:
            with patch.object(reranker, "chat_model", return_value=model), \
                    patch.object(reranker, "lookup", return_value=(None, None, None)):
                info = {}
                return reranker.rerank_candidates("q", candidates, 0, False, {}, info), info, model
        finally:
            execution.deadline_context.reset(token)

    def test_partial_scores_skip_a_retry_that_cannot_finish(self):
        partial = reranker.RerankResponse(candidates=[reranker.CandidateScore(source_key="SAC-1", relevance=.9, reason="r")])
        (scores, _), info, model = self.run_scores([partial, partial], seconds_left=3)
        self.assertEqual(set(scores), {"SAC-1"})
        self.assertEqual(info["partial_scores"], ["SAC-2"])
        self.assertEqual(model.with_structured_output.return_value.invoke.call_count, 1)

    def test_partial_scores_are_retried_when_time_allows(self):
        partial = reranker.RerankResponse(candidates=[reranker.CandidateScore(source_key="SAC-1", relevance=.9, reason="r")])
        full = reranker.RerankResponse(candidates=[reranker.CandidateScore(source_key=k, relevance=.9, reason="r")
                                                   for k in ("SAC-1", "SAC-2")])
        (scores, _), info, model = self.run_scores([partial, full], seconds_left=30)
        self.assertEqual(set(scores), {"SAC-1", "SAC-2"})
        self.assertNotIn("partial_scores", info)


class BoundedWorkTests(unittest.TestCase):
    def test_repeated_timeouts_cannot_create_unbounded_background_work(self):
        release = threading.Event()
        before = threading.active_count()
        timeouts = busy = 0
        try:
            for _ in range(30):
                try:
                    execution.call(lambda: release.wait(5), .01)
                except TimeoutError:
                    timeouts += 1
                except execution.StageUnavailable:
                    busy += 1
            # At most eight abandoned calls run; the rest are refused immediately.
            self.assertLessEqual(timeouts, 8)
            self.assertGreaterEqual(busy, 22)
            self.assertLessEqual(threading.active_count() - before, 8)
        finally:
            release.set()
        time.sleep(.2)


class DegradedAndConditionalResultTests(unittest.TestCase):
    setUp = test_routing.RoutingTests.setUp
    run_case = test_routing.RoutingTests.run_case

    def test_reranker_timeout_keeps_ordered_history_and_says_validation_is_incomplete(self):
        self.rerank.side_effect = TimeoutError()
        result = self.run_case()
        self.assertEqual(result["rerank_status"], "timeout")
        self.assertEqual(result["pool_candidates"][0]["key"], "SAC-100")
        self.assertEqual(result["assessment"]["outcome"], "validation_incomplete")
        self.assertTrue(result["assessment"]["human_review_required"])
        self.assertIn("AI validation incomplete", result["comment_body"])
        self.assertNotIn("No reliable workaround found", result["comment_body"])
        self.assertIn("SAC-100", result["comment_body"])
        self.assertEqual(result["candidates"][0]["relevance_verified"], False)

    def test_slow_successful_reranking_within_budget_is_used(self):
        def slow(query, candidates, *args):
            time.sleep(.3)
            return {c["key"]: {"llm_score": .95, "llm_reason": "Relevant"} for c in candidates}, None
        self.rerank.side_effect = slow
        result = self.run_case(settings={**DEFAULTS, "routing_rerank_timeout_seconds": 5,
                                         "public_base_url": "https://falloutassist.example"})
        self.assertEqual(result["rerank_status"], "success")
        self.assertEqual(result["assessment"]["outcome"], "supported_suggestion")

    def test_only_the_shortlist_is_sent_to_the_model(self):
        self.jira.search_local_history.return_value["candidates"] = [
            test_routing.source(f"SAC-{100 + n}") for n in range(15)]
        self.run_case(settings={**DEFAULTS, "rerank_shortlist_k": 4, "rovo_mcp_always_search": False,
                                "public_base_url": "https://falloutassist.example"})
        self.assertTrue(all(len(call.args[1]) <= 4 for call in self.rerank.call_args_list))

    def test_no_matches_and_technical_failure_are_different_outcomes(self):
        self.jira.search_local_history.return_value["candidates"] = []
        self.jira.search_rovo_candidates.return_value = {"candidates": [], "status": "success"}
        self.assertEqual(self.run_case()["assessment"]["outcome"], "no_matches")
        self.jira.search_local_history.side_effect = TimeoutError()
        self.jira.search_local_keyword_history.side_effect = TimeoutError()
        self.assertEqual(self.run_case(local_only=True)["assessment"]["outcome"], "dependency_unavailable")

    def test_conditional_destructive_fix_is_not_presented_as_high_confidence_approval(self):
        solution = "Replace active sim with wearable is incorrect order -cancelled"
        self.jira.search_local_history.return_value["candidates"] = [
            test_routing.source("SAC-900001", comment=WEARABLE, evidence_class="conditional_action",
                                evidence_conditions=["Confirm the order is incorrect before considering cancellation"],
                                destructive_action=True, resolution_comment_id="1000002")]
        self.draft.side_effect = lambda state: {"draft": test_routing.proposal("SAC-900001", solution, solution)}
        result = self.run_case()
        assessment = result["assessment"]
        self.assertEqual(assessment["outcome"], "conditional_suggestion")
        self.assertEqual(assessment["headline"], "Strong historical match — confirm the order is incorrect "
                                                 "before considering cancellation.")
        self.assertTrue(result["review_required"])
        self.assertEqual(assessment["sources"][0]["resolution_comment_id"], "1000002")
        self.assertIn("not a probability", assessment["similarity_note"])
        self.assertIn("Strong historical match", result["comment_body"])
        self.assertNotIn("High confidence", result["comment_body"])
        self.assertIn("Confirm the order is incorrect", result["comment_body"])


if __name__ == "__main__":
    unittest.main()
