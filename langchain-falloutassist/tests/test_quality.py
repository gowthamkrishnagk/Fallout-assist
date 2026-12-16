"""Regression checks for suggestion evidence and identical Jira source policies.

All Jira/model/index operations are mocked; persistence uses a temporary database.
"""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from falloutassist_next import plugins, quality, storage, workflow
from falloutassist_next.agent import DraftResponse
from falloutassist_next.config import DEFAULTS

STEP = "Suspend insurance"
ERROR = "HTTP 409: account exists"
ACTION = "Update the enrollment ID in Salesforce"
BODY = ACTION + "; Retry the failed step."


def source(key="SAC-100", **changes):
    return {"key": key, "type": "ticket", "step": STEP, "error": ERROR,
            "score": 0.95, "retrieval_score": 0.95, "comment": BODY,
            "url": "https://jira.invalid/browse/" + key, **changes}


def draft(key="SAC-100", text=ACTION, quote=ACTION, **changes):
    return {"decline": False, "steps": [{"source_key": key, "text": text,
                                          "source_excerpt": quote, **changes}]}


def assess(candidates, proposed, **context):
    return quality.proposal_quality(None, candidates, proposed, 0.7,
                                    {item["key"]: "high" for item in candidates},
                                    STEP, ERROR, context)


class EvidenceTests(unittest.TestCase):
    def test_shared_code_does_not_hide_opposite_or_unrelated_errors(self):
        for error in ("HTTP 409: account does not exist", "HTTP 409: invalid plan status",
                      "HTTP 500: account exists"):
            with self.subTest(error=error):
                self.assertFalse(quality.same_failure(STEP, ERROR, source(error=error)))

    def test_operation_and_order_context_conflicts_cannot_pass(self):
        self.assertFalse(quality.same_failure(STEP, ERROR, source(step="Resume insurance")))
        for name in ("order_type", "order_reason", "release"):
            with self.subTest(name=name):
                self.assertFalse(quality.same_failure(STEP, ERROR, source(**{name: "Old"}), {name: "New"}))
                self.assertFalse(quality.same_failure(STEP, ERROR, source(**{name: "Old"}), {}))
                self.assertTrue(quality.same_failure(STEP, ERROR, source(**{name: "Same"}), {name: "Same"}))

    def test_meaningful_numbers_are_preserved_but_labelled_instance_ids_can_differ(self):
        self.assertFalse(quality.same_failure(STEP, "Invalid product 12345678",
                                              source(error="Invalid product 87654321")))
        self.assertTrue(quality.same_failure(STEP, "Invalid status OrderId=12345678",
                                             source(error="Invalid status OrderId=87654321")))

    def test_order_fallout_identifier_values_do_not_hide_the_same_failure(self):
        cases = [
            ("19 | Duplicate indexed field value: MtxMobileDeviceAccessObject.AccessNumber=55500000007",
             "19 | Duplicate indexed field value: MtxMobileDeviceAccessObject.AccessNumber=55500000008"),
            ("The MSISDN 55500000007 is already Assigned.",
             "The MSISDN 55500000009 is already Assigned."),
            ("REST910-General error: Object with globalName having value '55500000010' already exists in task AddMsisdn",
             "REST910-General error: Object with globalName having value '55500000011' already exists in task AddMsisdn"),
        ]
        for query, candidate in cases:
            with self.subTest(query=query):
                self.assertTrue(quality.same_failure(STEP, query, source(error=candidate)))

    def test_identifier_normalization_keeps_error_codes_and_failure_meaning(self):
        cases = [
            ("14047 | Invalid MSISDN 55500000007", "14081 | Invalid MSISDN 55500000009"),
            ("123456 | Invalid MSISDN 55500000007", "654321 | Invalid MSISDN 55500000009"),
            ("19 | AccessNumber=55500000007 already exists", "19 | AccessNumber=55500000008 does not exist"),
            ("HTTP 409: status 123456", "HTTP 409: status 654321"),
            ("MSISDN already assigned", "MSISDN already cancelled"),
        ]
        for query, candidate in cases:
            with self.subTest(query=query):
                self.assertFalse(quality.same_failure(STEP, query, source(error=candidate)))

    def test_numeric_signs_and_comparison_operators_are_preserved(self):
        for first, second in (("HTTP 409: status=-1", "HTTP 409: status=1"),
                              ("HTTP 409: count < 2", "HTTP 409: count > 2")):
            with self.subTest(first=first):
                self.assertFalse(quality.same_failure(STEP, first, source(error=second)))
        self.assertFalse(quality.step_is_supported("Set plan status to 1", "Set plan status to -1"))

    def test_known_order_type_aliases_do_not_create_false_conflicts(self):
        self.assertTrue(quality.same_failure(STEP, ERROR, source(order_type="Change order"),
                                             {"order_type": "Change"}))

    def test_supporting_excerpt_must_preserve_technical_case(self):
        self.assertFalse(quality.evidence_quote_is_present("Update productId in Salesforce",
                                                           "Update ProductID in Salesforce"))
        self.assertFalse(quality.step_is_supported("Update productId in Salesforce",
                                                   "Update ProductID in Salesforce"))

    def test_negation_conditions_objects_and_values_cannot_be_dropped_or_changed(self):
        pairs = [("Delete the account", "Do not delete the account"),
                 ("Retry the failed step", "Retry the failed step without proration"),
                 ("Delete the account", "Delete the test account"),
                 ("Update plan status to active", "Update plan status to suspended"),
                 ("Change status from active to suspended", "Change status from suspended to active"),
                 ("Update the plan status", "If the account is suspended, update the plan status"),
                 ("Delete the account", "Retry the Delete Account step")]
        for action, quote in pairs:
            with self.subTest(action=action, quote=quote):
                self.assertFalse(quality.step_is_supported(action, quote))

    def test_tense_articles_and_faithful_qualified_actions_are_supported(self):
        self.assertTrue(quality.step_is_supported(ACTION, "Updated the enrollment ID in Salesforce"))
        instruction = "Retry the failed step without proration"
        self.assertTrue(quality.step_is_supported(instruction, instruction))

    def test_cherry_picked_excerpt_cannot_hide_full_resolution_condition(self):
        candidate = source(comment="Do not delete the account. " + BODY)
        self.assertNotEqual(assess([candidate], draft())[0], "high")

    def test_action_must_be_in_solution_not_an_unrelated_table_field(self):
        body = "|Cause|" + ACTION + "|\n|Solution applied|Reset the enrollment status in Salesforce|"
        self.assertNotEqual(assess([source(comment=body)], draft())[0], "high")

    def test_every_primary_and_additional_source_must_match_failure(self):
        a, b = source(), source("SAC-101", error="HTTP 500: internal failure")
        self.assertNotEqual(assess([a, b], draft("SAC-101"))[0], "high")
        support = {"source_key": b["key"], "source_excerpt": ACTION}
        self.assertNotEqual(assess([a, b], draft(supporting_sources=[support]))[0], "high")

    def test_every_additional_source_must_support_the_same_action(self):
        b = source("SAC-101", comment="Delete the enrollment ID in Salesforce")
        support = {"source_key": b["key"], "source_excerpt": b["comment"]}
        self.assertNotEqual(assess([source(), b], draft(supporting_sources=[support]))[0], "high")

    def test_each_cited_source_needs_threshold_feedback_and_outcome_eligibility(self):
        for changes in ({"score": 0.6}, {"score": float("nan")}, {"feedback_net": -1},
                        {"automated_failures": 2, "automated_successes": 1}):
            with self.subTest(changes=changes):
                self.assertNotEqual(assess([source(**changes)], draft())[0], "high")

    def test_invalid_first_candidate_does_not_block_valid_alternative(self):
        bad, good = source(error="HTTP 500: internal failure"), source("SAC-101")
        self.assertEqual(assess([bad, good], draft(good["key"]))[0], "high")

    def test_stale_high_tier_cannot_override_a_placeholder_resolution(self):
        self.assertNotEqual(assess([source(comment="1. Completed")], draft())[0], "high")

    def test_action_sequence_must_follow_documented_order(self):
        proposed = draft(text="Retry the failed step", quote="Retry the failed step")
        proposed["steps"].append(draft()["steps"][0])
        self.assertNotEqual(assess([source()], proposed)[0], "high")
        self.assertFalse(quality.step_is_supported("Retry the failed step; " + ACTION, BODY))

    def test_retry_cannot_omit_the_documented_correction_prerequisite(self):
        self.assertNotEqual(assess([source()], draft(text="Retry the failed step",
                                                     quote="Retry the failed step"))[0], "high")

    def test_supervisor_cannot_silently_remove_retained_action_support(self):
        support = {"source_key": "SAC-101", "source_excerpt": ACTION}
        revised = quality.preserve_supporting_sources(draft(supporting_sources=[support]), draft())
        self.assertEqual(revised["steps"][0]["supporting_sources"], [support])
        candidates = [source(), source("SAC-101", error="HTTP 500: internal failure")]
        self.assertNotEqual(assess(candidates, revised)[0], "high")

    def test_supervisor_schema_retains_additional_source_citations(self):
        proposed = {**draft(supporting_sources=[{"source_key": "SAC-101", "source_excerpt": ACTION}]),
                    "reason": "Historical evidence"}
        self.assertEqual(DraftResponse.model_validate(proposed).model_dump()["steps"][0]["supporting_sources"],
                         proposed["steps"][0]["supporting_sources"])

    def test_same_ticket_found_by_both_paths_can_support_a_faithful_procedure(self):
        proposed = draft(text=BODY, quote=BODY,
                         supporting_sources=[{"source_key": "SAC-100", "source_excerpt": BODY}])
        self.assertEqual(assess([source()], proposed)[0], "high")

    def test_approved_rule_draft_must_preserve_approved_action(self):
        rule = {"id": "one", "workaround_text": ACTION}
        self.assertEqual(quality.proposal_quality(rule, [], draft("RULE:one"), .7, {})[0], "high")
        self.assertNotEqual(quality.proposal_quality(rule, [], draft("RULE:one", text="Delete account"), .7, {})[0], "high")


class SourceQualityTests(unittest.TestCase):
    def test_already_cancelled_status_cannot_outrank_a_specific_recorded_resolution(self):
        outcome = source("SAC-900004", comment="| Solution applied | Order was already cancelled in Salesforce |")
        resolution = source("SAC-900001", comment="| Solution applied | Replace active sim with wearable is incorrect order -cancelled |")
        self.assertEqual(quality.source_quality("ticket", outcome, outcome["comment"])[0], "low")
        self.assertEqual(quality.source_quality("ticket", resolution, resolution["comment"])[0], "high")
        ordered = quality.prioritize_candidates([outcome, resolution], 0.7,
            {outcome["key"]: "high", resolution["key"]: "high"}, STEP, ERROR)
        self.assertEqual(ordered[0]["key"], "SAC-900001")

    def test_administrative_numbering_cannot_promote_placeholder_solution(self):
        body = "1. Check ticket closure status\n|Solution applied|Completed the step|"
        self.assertEqual(quality.source_quality("ticket", source(), body)[0], "low")

    def test_clear_table_or_plain_solution_does_not_need_numbering(self):
        for body in (BODY, "|Cause|Duplicate enrollment|\n|Solution applied|" + BODY + "|"):
            with self.subTest(body=body):
                tier, reasons = quality.source_quality("ticket", source(), body)
                self.assertEqual(tier, "high")
                self.assertIn("Automatically assessed", reasons[0])
                self.assertNotIn("reviewed", " ".join(reasons))

    def test_multiline_solution_and_customer_action_are_retained(self):
        body = "|Solution applied|1. " + ACTION + "\n2. Retry the failed step|\n|Customer action|Verify successful completion|"
        self.assertIn("2. Retry", quality.resolution_text(body))
        self.assertIn("Verify successful completion", quality.resolution_evidence(body))
        self.assertEqual(quality.source_quality("ticket", source(), body)[0], "high")

    def test_empty_solution_does_not_fall_back_to_other_actions(self):
        body = "|Solution applied| |\n|Customer action|Create a new ticket|"
        self.assertEqual(quality.resolution_text(body), "")
        self.assertEqual(quality.source_quality("ticket", source(), body)[0], "low")

    def test_verification_only_is_not_a_high_quality_corrective_procedure(self):
        self.assertNotEqual(quality.source_quality("ticket", source(), "Verify the account is active")[0], "high")

    def test_structured_fix_markers_are_not_part_of_the_action_evidence(self):
        body = "=== FIX ===\n1. " + ACTION + "\n2. Retry the failed step\n=== END ==="
        self.assertEqual(quality.source_quality("ticket", source(), body)[0], "high")
        self.assertNotIn("===", quality.resolution_text(body))


class WorkflowSelectionTests(unittest.TestCase):
    def test_eligible_candidate_is_selected_before_review_pool_is_cut(self):
        bad, good = source(error="HTTP 500: internal failure"), source("SAC-101", retrieval_score=.7)
        state = {"candidates": [bad, good], "source_tiers": {bad["key"]: "high", good["key"]: "high"},
                 "history": {"query_step": STEP, "query_error": ERROR},
                 "settings": {**DEFAULTS, "llm_rerank_enabled": False, "jira_review_top_k": 1},
                 "issue": {"query_text": f"Failed Step: {STEP}\nError: {ERROR}"}}
        with patch.object(storage, "feedback_stats", return_value={"up": 0, "down": 0}):
            result = workflow._rerank(state)
        self.assertEqual([item["key"] for item in result["candidates"]], [good["key"]])
        self.assertEqual(result["rerank"][0]["composite_score"], 1.0)
        self.assertEqual(result["rerank"][0]["eligibility_tier"], "high")

    def test_comment_attributes_the_actual_action_source(self):
        a, b = source(), source("SAC-101", workaround_version={
            "id": "version-2", "version_number": 2, "releases": ["R3"]})
        state = {"candidates": [a, b], "source_tiers": {a["key"]: "high", b["key"]: "high"},
                 "history": {"query_step": STEP, "query_error": ERROR}, "draft": draft(b["key"]),
                 "settings": dict(DEFAULTS),
                 "issue": {"key": "SAC-200", "query_text": f"Failed Step: {STEP}\nError: {ERROR}"}}
        state.update(workflow._gate(state))
        self.assertEqual(state["tier"], "high")
        with patch.object(workflow, "feedback_secret", return_value=""):
            body = workflow._comment(state)["comment_body"]
        self.assertIn("*Source:* [SAC-101|", body)
        self.assertIn("Resolution version: v2 (R3)", body)
        self.assertNotIn("*Source:* [SAC-100|", body)

    def test_medium_suggestion_also_shows_resolution_version(self):
        candidate = source(workaround_version={
            "id": "version-3", "version_number": 3, "releases": []})
        state = {"candidates": [candidate], "settings": dict(DEFAULTS),
                 "issue": {"key": "SAC-200"}, "tier": "medium",
                 "review_required": True, "draft": draft(),
                 "supervisor_result": {"confidence": "medium", "draft": draft()}}
        with patch.object(workflow, "feedback_secret", return_value=""):
            body = workflow._comment(state)["comment_body"]
        self.assertIn("Resolution version: v3 (release not recorded)", body)

    def test_comment_uses_readable_jira_layout_and_escapes_ticket_text(self):
        candidate = source()
        text = "Clean up the duplicate entry in Matrixx; Retry the failed step"
        state = {"candidates": [candidate], "settings": dict(DEFAULTS), "tier": "medium",
                 "review_required": True,
                 "reasons": ["Historical procedures need prerequisite comparison before execution"],
                 "draft": draft(text=text), "supervisor_result": {"confidence": "medium", "draft": draft(text=text)},
                 "issue": {"key": "SAC-200", "ticket_context": {"values": {
                     "step": STEP, "error": "19 | Duplicate [Processed by node-1] {x}"}}}}
        with patch.object(workflow, "feedback_secret", return_value=""):
            body = workflow._comment(state)["comment_body"]
        # The 8010 layout comes first, word for word; everything else is below it.
        self.assertTrue(body.startswith(
            "*💡 Suggested workaround* — matched SAC-100 · Medium confidence\n\n=== FIX ===\n"
            "1. Clean up the duplicate entry in Matrixx\n2. Retry the failed step\n=== END ===\n"), body[:300])
        top, evidence = body.split("h4. 🔎 Evidence and checks")
        self.assertIn("Human review required before use.", evidence)
        self.assertTrue(top.rstrip("\n-").endswith(workflow.COMMENT_FOOTER))
        self.assertIn("*Matched tickets*\n* [SAC-100|https://jira.invalid/browse/SAC-100]", top)
        self.assertIn("← *the fix above*", top)
        self.assertIn("⚠️ *Verify before acting*", top)
        self.assertNotIn("{panel", top)
        self.assertNotIn("source:", top)
        self.assertEqual(body.count("Clean up the duplicate entry in Matrixx"), 1)
        self.assertIn("*Source:* [SAC-100|https://jira.invalid/browse/SAC-100]", body)
        self.assertIn("{panel:title=⚠️ Before you act|", body)
        self.assertIn("* Historical procedures differ", body)
        self.assertIn("||Error|19 \\| Duplicate \\[Processed by node-1\\] \\{x\\}|", body)
        self.assertNotIn("suggestion is loading", body)
        self.assertEqual(body.count("{panel:"), body.count("{panel}"))
        with patch.object(workflow, "feedback_secret", return_value=""):
            low = workflow._comment({**state, "tier": "low"})["comment_body"]
        self.assertNotIn("suggestion is loading", low)
        self.assertEqual(low.count("{panel:"), low.count("{panel}"))

    def test_low_comment_says_no_fix_once_without_fix_warnings(self):
        candidates = [{**source(f"SAC-{n}"), "comment": "", "composite_score": .64} for n in range(1, 6)]
        state = {"candidates": candidates, "settings": dict(DEFAULTS), "tier": "low", "draft": {},
                 "reasons": ["Ticket context and applicability need review"], "issue": {"key": "SAC-200"}}
        with patch.object(workflow, "feedback_secret", return_value=""):
            body = workflow._comment(state)["comment_body"]
        self.assertTrue(body.startswith("*💡 Suggested workaround* — No reliable workaround found\n"))
        self.assertNotIn("=== FIX ===", body)
        self.assertEqual(body.count("No fix is suggested."), 1)
        self.assertEqual(body.count("No past ticket gave a fix that fits this failure."), 1)
        self.assertNotIn("Suggested fix", body)
        self.assertNotIn("Before you act", body)
        self.assertNotIn("before using this suggestion", body)
        self.assertNotIn("matches the historical source", body)
        self.assertIn("*Closest past tickets*\n* [SAC-1|", body)
        self.assertEqual(body.count(" · 64%"), 5)
        self.assertNotIn("the fix above", body)
        self.assertEqual(body.count("{panel:"), body.count("{panel}"))

    def test_fix_shows_grounded_llm_explanation_and_drops_unsafe_bullets(self):
        explained = {**draft(), "explanation": [
            "SAC-100 failed at the same Suspend insurance step with the same 409 error.",
            "SAC-999 had this error too.",  # Not a selected source.
            "This fix will definitely fix the order.",
            "Confirm the enrollment ID still exists before updating it."]}
        state = {"candidates": [source()], "settings": dict(DEFAULTS), "tier": "medium",
                 "review_required": True, "draft": explained,
                 "supervisor_result": {"confidence": "medium", "draft": explained},
                 "issue": {"key": "SAC-200"}}
        with patch.object(workflow, "feedback_secret", return_value=""):
            body = workflow._comment(state)["comment_body"]
        self.assertIn("*Why this fix was suggested:*\n"
                      "* SAC-100 failed at the same Suspend insurance step with the same 409 error.\n"
                      "* Confirm the enrollment ID still exists before updating it.", body)
        self.assertNotIn("SAC-999", body)
        self.assertNotIn("definitely", body)
        self.assertLess(body.index("Why this fix was suggested"), body.index("*Source:*"))

    def test_fix_without_llm_explanation_compares_ticket_and_source_fields(self):
        candidate = source(order_type="Change", order_reason="Upgrade")
        state = {"candidates": [candidate], "settings": dict(DEFAULTS), "tier": "medium",
                 "review_required": True, "draft": draft(),
                 "supervisor_result": {"confidence": "medium", "draft": draft()},
                 "issue": {"key": "SAC-200", "ticket_context": {"values": {
                     "step": STEP, "error": ERROR, "order_type": "change", "order_reason": "Port In"}}}}
        with patch.object(workflow, "feedback_secret", return_value=""):
            body = workflow._comment(state)["comment_body"]
        self.assertIn("* SAC-100 failed at the same step (Suspend insurance).", body)
        self.assertIn("* SAC-100 had the same error.", body)
        self.assertIn("* Same order type as SAC-100 (change).", body)
        self.assertIn("* Different order reason: this ticket is Port In, SAC-100 was Upgrade. Check prerequisites.", body)
        state["issue"]["ticket_context"]["values"]["error"] = "The MSISDN 55500000012 does not exist in UIV."
        state["candidates"] = [source(error="The MSISDN 55500000013 does not exist in UIV.")]
        with patch.object(workflow, "feedback_secret", return_value=""):
            body = workflow._comment(state)["comment_body"]
        self.assertIn("* SAC-100 had the same error, apart from IDs or timestamps.", body)

    def test_draft_prompt_gives_the_llm_ticket_context_and_asks_for_explanation(self):
        from falloutassist_next import agent
        captured = {}

        class FakeAgent:
            def invoke(self, payload, config):
                captured["prompt"] = payload["messages"][0]["content"]
                return {"structured_response": agent.DraftResponse(
                    decline=False, reason="ok", steps=[], explanation=["SAC-100 has the same error."])}

        context = {"values": {"order_type": "Change", "target_system": "Asurion"}, "unknown_fields": ["release"]}
        with patch.object(agent, "chat_model"), patch.object(agent, "create_agent", return_value=FakeAgent()):
            result, _ = agent.draft_fix("Failed Step: x", [source(summary="Suspend failed", resolution_at="2026-09-01T00:00:00")],
                                        0, False, context)
        prompt = captured["prompt"]
        self.assertIn("Current ticket context:\n- order type: Change\n- target system: Asurion\n- not stated in the ticket: release", prompt)
        self.assertIn("summary=Suspend failed", prompt)
        self.assertIn("resolved=2026-09-01", prompt)
        self.assertIn("In explanation, give up to 4 short bullets", prompt)
        self.assertEqual(result["explanation"], ["SAC-100 has the same error."])

    def test_draft_runs_one_synthesis_over_the_package_and_never_pastes_the_note(self):
        table = "|Cause|NA|\n|Solution applied|updated the enrollment id in salesforce, retried the step|\n|System modified|SF|"
        state = {"id": "inv-1", "issue_key": "SAC-200", "candidates": [source(comment=table)], "rule": None,
                 "history": {"query_step": STEP, "query_error": ERROR},
                 "settings": {**DEFAULTS, "temperature": 0, "langfuse_enabled": False, "semantic_cache_enabled": False},
                 "issue": {"key": "SAC-200", "query_text": f"Failed Step: {STEP}\nError: {ERROR}",
                           "ticket_context": {"values": {"step": STEP, "error": ERROR}}}}
        synthesized = {"summary": "Enrollment ID", "why_relevant": ["SAC-100 failed at the same step."], "options": [
            {"label": "", "applies_when": "", "steps": [
                {"instruction": "Update the enrollment ID in Salesforce.", "kind": "action", "condition": "",
                 "source_refs": [{"source_id": "SAC-100", "excerpt": "updated the enrollment id in salesforce"}]},
                {"instruction": "Retry the step.", "kind": "action", "condition": "",
                 "source_refs": [{"source_id": "SAC-100", "excerpt": "retried the step"}]}]}]}
        with patch("falloutassist_next.procedure._invoke_model", return_value=synthesized) as model:
            result = workflow._draft_impl(state)
        model.assert_called_once()
        self.assertEqual([step["text"] for step in result["draft"]["steps"]],
                         ["Update the enrollment ID in Salesforce.", "Retry the step."])
        self.assertEqual(result["procedure"]["validation_status"], "validated")
        self.assertNotIn("|Solution applied|", str(result["draft"]))

    def test_past_tense_notes_become_instructions_with_outcome_and_cause_apart(self):
        view = quality.instruction_view
        self.assertEqual(view(["updated the account status in aria, retried the step"])[0],
                         ["Update the account status in aria, retry the step"])
        instructions, outcomes, causes = view([
            "The SIM type was changed from Physical SIM to eSIM as per the request, and the order was retried.",
            "The order has been successfully activated. The issue occurred because the order was a Physical SIM Swap."])
        self.assertEqual(instructions, ["Change the SIM type from Physical SIM to eSIM as per the request, and retry the order."])
        self.assertEqual(outcomes, ["The order has been successfully activated."])
        self.assertEqual(causes, ["The issue occurred because the order was a Physical SIM Swap."])
        self.assertEqual(view(["Provisioned the line in Nokia and placed the line in quarantined state"])[0],
                         ["Provision the line in Nokia and place the line in quarantined state"])
        self.assertEqual(view(["As per L2 complete the step", "Order activated"]),
                         (["As per L2 complete the step"], ["Order activated"], []))
        # Negation, half-convertible notes and outcome-only fixes keep their original words.
        self.assertEqual(view(["We have not updated the account status"])[0], ["We have not updated the account status"])
        self.assertEqual(view(["Reprovision completed in nokia and retried"])[0], ["Reprovision completed in nokia and retried"])
        # An outcome never moves back into the instruction list, even when nothing else is left.
        self.assertEqual(view(["Order activated"]), ([], ["Order activated"], []))

    def test_comment_shows_instructions_and_keeps_rule_text_exact(self):
        note = "updated the oli id from aria"
        state = {"candidates": [source(comment=note)], "settings": dict(DEFAULTS), "tier": "medium",
                 "review_required": True, "draft": draft(text=note, quote=note),
                 "supervisor_result": {"confidence": "medium", "draft": draft(text=note, quote=note)},
                 "issue": {"key": "SAC-200"}}
        with patch.object(workflow, "feedback_secret", return_value=""):
            body = workflow._comment(state)["comment_body"]
        self.assertIn("=== FIX ===\n1. Update the oli id from aria\n=== END ===", body)

    def test_review_lead_is_drafted_from_review_sources_when_time_allows(self):
        reviewed = source("SAC-1")
        state = {"review_required": True, "deadline": workflow.monotonic() + 60, "candidates": [reviewed, source("SAC-2")]}
        with patch.object(workflow, "_review_candidates", return_value=[reviewed]):
            self.assertEqual(workflow._writer_route(state), "jira")
            self.assertEqual(workflow._writer_route({**state, "deadline": workflow.monotonic() + 10}), "review")
            # After local + Rovo retrieval, reviewable evidence is also synthesized when time allows.
            self.assertEqual(workflow._writer_route({**state, "retrieval_phase": "combined"}), "jira")
        self.assertEqual(workflow._writer_route({**state, "retrieval_phase": "combined"}), "review")
        with patch.object(workflow, "_review_candidates", return_value=[]):
            self.assertEqual(workflow._writer_route(state), "review")
        seen = {}
        specialist = type("S", (), {"invoke": lambda self, context: seen.update(context) or
                                    {"draft": {"decline": True, "steps": [], "reason": "no"}}})()
        full = {**state, "id": "inv-1", "issue_key": "SAC-200", "rule": None,
                "settings": {**DEFAULTS, "temperature": 0, "langfuse_enabled": False},
                "history": {"query_step": STEP, "query_error": ERROR},
                "issue": {"key": "SAC-200", "query_text": "x"}}
        with patch.object(workflow, "_review_candidates", return_value=[reviewed]), \
             patch.object(workflow.specialist_registry, "get", return_value=specialist):
            result = workflow._draft_impl(full)
        # Only review-eligible sources enter the package; a decline keeps them as labelled history.
        self.assertEqual([row["id"] for row in seen["package"]["sources"]], ["SAC-1"])
        self.assertEqual(result["draft"]["steps"], [])
        self.assertTrue(result["review_required"])

    def test_related_failures_are_reviewable_but_never_the_same_failure(self):
        relation = quality.failure_relation
        nokia = "Provisioning failed during rollback due to error 2001 FORMAT ERROR"
        self.assertEqual(relation("Nokia IMSI Changeover PD", nokia,
                                  source(step="Nokia IMSI Changeover PD DESIM for SES", error=nokia)), "related")
        self.assertEqual(relation("Order Delivery via BlueIQ | Reverse Logistics", ERROR,
                                  source(step="Order Delivery via BlueIQ")), "related")
        self.assertEqual(relation(STEP, ERROR, source(step="Resume insurance")), "")
        self.assertEqual(relation("Nokia Create Line", ERROR, source(step="Nokia Delete Line")), "")
        voice = "Mobile Voice Service {} does not exist for customer {}."
        self.assertEqual(relation(STEP, voice.format("55500000014", "001Xx00000DEMO4"),
                                  source(error=voice.format("55500000015", "001Xx00000DEMO5"))), "same")
        self.assertEqual(relation(STEP, ERROR, source(order_reason="Trade-In"), {"order_reason": "Buyers Remorse"}), "related")
        self.assertEqual(relation(STEP, ERROR, source(account_type="B2B"), {"account_type": "B2C"}), "related")
        # Same step and error under another order type is a precedent for review, not a different failure.
        self.assertEqual(relation(STEP, ERROR, source(order_type="Add"), {"order_type": "Change"}), "related")
        self.assertEqual(relation(STEP, ERROR, source(release="R1"), {"release": "R2"}), "")
        self.assertEqual(relation("(Suspend) Insurance details to Asurion", ERROR,
                                  source(step="Insurance Details to Asurion")), "related")
        self.assertEqual(relation("Resume Insurance details to Asurion", ERROR,
                                  source(step="(Suspend) Insurance details to Asurion")), "")
        self.assertEqual(relation(STEP, ERROR.replace("account", "product"), source(order_type="Change"),
                                  {"order_type": "Change"}), "")
        self.assertEqual(relation(STEP, ERROR, source(billing_type="Prepaid"), {"billing_type": "Postpaid"}), "")
        self.assertEqual(relation(STEP, "HTTP 500: other", source()), "")

    def test_resolution_quality_ranks_team_format_above_chatter_like_8010(self):
        table = "|Cause|No ICCID in UIV|\n|Solution applied|Run the integration procedure again|\n|System modified|SF|"
        self.assertGreater(quality.resolution_quality({"comment": table}),
                           quality.resolution_quality({"comment": "As per L2 complete the step"}))
        self.assertLess(quality.resolution_quality({"comment": "Retry/ Failed with Order already exists/ complete the step"}),
                        quality.resolution_quality({"comment": "Retry the failed step after clearing the order"}))
        self.assertTrue(quality.noisy_resolution("[Plan Activated in Aria|https://example.atlassian.net/browse/SAC-1]"))
        self.assertTrue(quality.noisy_resolution("As advised by victoria/ wrong order type/ cancelled"))
        self.assertFalse(quality.noisy_resolution("Update the enrollment id and retry the step"))

    def test_structured_or_noisy_notes_always_go_to_synthesis_never_pasted(self):
        from falloutassist_next import procedure
        from falloutassist_next.jira_specialist import JiraSuggestionSpecialist
        for comment in ("|Solution applied|Retry/ Failed with Order already exists/ complete the step|",
                        "=== FIX ===\n1. Update the enrollment ID in Salesforce\n=== END ==="):
            with self.subTest(comment=comment[:20]):
                package = procedure.build_package({"key": "SAC-200"}, [source("SAC-1", comment=comment)], {}, STEP, ERROR, {})
                with patch("falloutassist_next.procedure._invoke_model", return_value={"decline": True, "options": []}) as model:
                    result = JiraSuggestionSpecialist().invoke({"package": package, "temperature": 0, "timeout": 5,
                                                                "use_cache": False})
                model.assert_called_once()
                self.assertEqual(result["draft"]["steps"], [])
                self.assertNotEqual(result["draft"].get("reason"), "Structured historical fix")

    def test_matching_sops_are_found_apart_from_the_ticket_search(self):
        from falloutassist_next import history
        rows = {
            "DOC:a:1": {"source_type": "doc", "step": STEP, "error": ERROR, "body": "Update the enrollment ID; Retry",
                        "summary": "Enrollment SOP", "url": "/api/documents/a/file", "metadata": {}},
            "DOC:b:1": {"source_type": "doc", "step": "Other step", "error": "HTTP 409: account exists already",
                        "body": "Close the account", "summary": "Close SOP", "url": "/api/documents/b/file",
                        "metadata": {}},
            "DOC:c:1": {"source_type": "doc", "step": STEP, "error": "HTTP 500: server down",
                        "body": "Restart the server", "summary": "Wrong code", "url": "/api/documents/c/file",
                        "metadata": {}},
        }
        class DB:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def execute(self, sql): return [(key,) for key in rows]
        query = f"Failed Step: {STEP}\nError: {ERROR}"
        with patch.object(history.storage, "connect", return_value=DB()), \
             patch.object(history.storage, "source_document", side_effect=lambda key: {**rows[key], "issue_updated": ""}), \
             patch.object(history.storage, "source_tier", return_value="high"), \
             patch.object(history.storage, "current_workaround_version", return_value=None), \
             patch.object(history.storage, "feedback_net", return_value=0), \
             patch.object(history.storage, "settings", return_value=dict(DEFAULTS)), \
             patch.object(history, "rank_candidate", side_effect=lambda candidate, *args: candidate):
            found = history.sop_candidates(query, set())
            excluded = history.sop_candidates(query, {"DOC:a:1"})
        self.assertEqual(found[0]["key"], "DOC:a:1")
        self.assertEqual(found[0]["score"], 1.0)
        self.assertEqual(found[0]["retrieval_origins"], ["local", "sop"])
        self.assertNotIn("DOC:c:1", [item["key"] for item in found])
        self.assertNotIn("DOC:a:1", [item["key"] for item in excluded])

    def test_sop_order_lists_and_index_sheet_suffixes_still_match(self):
        from falloutassist_next import history
        self.assertTrue(quality.context_value_matches("order_reason", "Change Plan", "Cancel Insurance, Change Plan"))
        self.assertFalse(quality.context_value_matches("order_reason", "Port Out", "Cancel Insurance, Change Plan"))
        self.assertTrue(quality.context_value_matches("order_type", "Change order", "Change / Disconnect"))
        self.assertFalse(quality.context_value_matches("order_reason", "Order", "Port Order"))
        error = "14047 | Invalid client plan instance identifier"
        sop = {"step": "Cancel Installment in Aria", "error": error + "_Port Out",
               "order_type": "Disconnect", "order_reason": "Cancel Insurance, Change Plan"}
        context = {"order_type": "Disconnect", "order_reason": "Port Out"}
        self.assertAlmostEqual(history._sop_match("Cancel Installment in Aria", error, sop, context), 0.81)
        self.assertEqual(history._sop_match("Cancel Installment in Aria", error,
                                            {**sop, "order_type": "Change"}, context), 0.0)
        self.assertEqual(history._sop_match("Cancel Installment in Aria", "1016 | invalid input", sop, context), 0.0)
        self.assertEqual(history._sop_match("Cancel Installment in Aria", error,
                                            {**sop, "error": error, "order_reason": "Port Out"}, context), 1.0)

    def test_strong_sop_match_is_a_review_source(self):
        sop = source("DOC:a:1", type="doc", step="Other step", retrieval_origins=["local", "sop"], sop_match=0.81)
        weak = {**sop, "key": "DOC:b:1", "sop_match": 0.7}
        state = {"issue_load_status": "success", "candidates": [sop, weak], "settings": dict(DEFAULTS),
                 "history": {"query_step": STEP, "query_error": ERROR}, "issue": {"query_text": "x"}}
        with patch.object(workflow, "source_quality", return_value=("medium", [])), \
             patch.object(workflow, "routing_source_quality", return_value=("medium", [])):
            self.assertEqual([item["key"] for item in workflow._review_candidates(state)], ["DOC:a:1"])

    def test_sop_procedure_for_the_failed_step_is_the_evidence(self):
        body = ("STANDARD OPERATION PROCEDURE\nStep Name: Cancel Addon\nWorkaround to fix:\n- Update the addon OLI\n"
                "- Retrigger the failed Orchestration Item\n\nOrder Type: Disconnect\nFailed Step: Cancel Installment in Aria\n"
                "Workaround Steps:\n> Open the msisdn in aria\n> copy the orderitem id\n> retry the failed step\n")
        quote = "> Open the msisdn in aria\n> copy the orderitem id\n> retry the failed step"
        self.assertEqual(quality.doc_procedure(body, "Cancel Installment in Aria"), quote)
        self.assertTrue(quality.doc_procedure(body, "Unknown").startswith("- Update the addon OLI"))
        sop = source("DOC:a:1", type="doc", step="Cancel Installment in Aria", comment=body)
        cited = {"decline": False, "steps": [{"source_key": "DOC:a:1", "source_excerpt": quote,
                 "text": "Open the msisdn in aria; copy the orderitem id; retry the failed step"}]}
        self.assertEqual(quality.draft_support_reasons([sop], cited), [])
        partial = {"decline": False, "steps": [{"source_key": "DOC:a:1", "source_excerpt": quote,
                   "text": "copy the orderitem id; retry the failed step"}]}
        self.assertNotEqual(quality.draft_support_reasons([sop], partial), [])

    def test_comment_names_an_sop_source_by_title(self):
        sop = source("DOC:a:1", type="doc", summary="14047 Invalid client plan instance identifier",
                     url="https://jira.invalid/api/documents/a/file")
        self.assertEqual(workflow._source_label(sop, "DOC:a:1"), "SOP: 14047 Invalid client plan instance identifier")
        self.assertEqual(workflow._source_label(source(), "SAC-100"), "SAC-100")

    def test_drafting_prompt_combines_sop_and_jira_sources(self):
        from falloutassist_next import agent
        captured = {}
        class FakeAgent:
            def invoke(self, payload, config):
                captured["prompt"] = payload["messages"][0]["content"]
                return {"structured_response": agent.DraftResponse(decline=True, reason="x", steps=[])}
        sop = source("DOC:a:1", type="doc", summary="Enrollment SOP", comment="Update the enrollment ID; Retry")
        with patch.object(agent, "chat_model"), patch.object(agent, "create_agent", return_value=FakeAgent()):
            agent.draft_fix("Failed Step: x", [source(), sop], 0, False)
        self.assertIn("- SAC-100 [past Jira ticket]:", captured["prompt"])
        self.assertIn("- DOC:a:1 [SOP: Enrollment SOP]:", captured["prompt"])
        self.assertIn("procedure=Update the enrollment ID; Retry", captured["prompt"])
        self.assertIn("when an SOP covers this failed step and error, follow its procedure", captured["prompt"])

    def test_long_evidence_is_cut_but_never_the_fix_or_the_marker(self):
        state = {"candidates": [source()], "settings": dict(DEFAULTS), "tier": "medium", "review_required": True,
                 "draft": draft(), "supervisor_result": {"confidence": "medium", "draft": draft()},
                 "issue": {"key": "SAC-200"}, "specialist_findings": {"salesforce": {"findings": [
                     {"Name": "x" * 390, "Status": str(n)} for n in range(10)]}, "other": {"findings": [
                         {"note": "y" * 390, "n": n} for n in range(10)]}, "more": {"findings": [
                             {"note": "z" * 390, "n": n} for n in range(10)]}}}
        with patch.object(workflow, "feedback_secret", return_value=""):
            body = workflow._comment(state)["comment_body"]
        self.assertLessEqual(len(body), workflow.MAX_COMMENT)
        self.assertIn("=== END ===", body)
        self.assertIn(workflow.COMMENT_FOOTER, body)
        self.assertEqual(body.count("{panel:"), body.count("{panel}"))

    def test_8010_ingest_never_learns_our_own_comment_as_a_fix(self):
        from falloutassist_next.legacy8010 import ingest_rules
        state = {"candidates": [source()], "settings": dict(DEFAULTS), "tier": "medium", "review_required": True,
                 "draft": draft(), "supervisor_result": {"confidence": "medium", "draft": draft()},
                 "issue": {"key": "SAC-200"}}
        with patch.object(workflow, "feedback_secret", return_value=""):
            body = workflow._comment(state)["comment_body"]
        self.assertTrue(ingest_rules._is_own_comment(body))

    def test_low_comment_shows_past_notes_in_their_own_panel(self):
        candidates = [{**source("SAC-1"), "composite_score": .7}, {**source("SAC-2"), "composite_score": .6}]
        state = {"candidates": candidates, "settings": dict(DEFAULTS), "tier": "low", "draft": {},
                 "issue": {"key": "SAC-200"}}
        with patch.object(workflow, "feedback_secret", return_value=""), \
             patch.object(workflow, "_review_candidates", return_value=candidates):
            body = workflow._comment(state)["comment_body"]
        self.assertIn("{panel:title=📝 Notes from similar past tickets (not verified for this ticket)|", body)
        self.assertIn("] · 70%", body)
        self.assertEqual(body.count("{panel:"), body.count("{panel}"))


class SourceSelectionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        connect = storage.connect
        path = Path(directory.name) / "quality.sqlite3"
        for mock in (patch.object(storage, "database_backend", return_value="sqlite"),
                     patch.object(storage, "connect", side_effect=lambda: connect(path)),
                     patch.object(plugins, "required_env", return_value="project=SAC"),
                     patch.object(plugins.JiraPlugin, "base_url", return_value="https://jira.invalid")):
            mock.start()
            self.addCleanup(mock.stop)
        storage.initialize()
        self.plugin = plugins.JiraPlugin()
        self.good = {"id": "good", "body": "|Solution applied|" + BODY + "|\n|Order Type Failed|Change order|",
                     "created": "2026-10-01T10:00:00Z", "author": {"accountId": "engineer"}}
        self.issue = {"key": "SAC-100", "fields": {
            "summary": "Failure", "description": f"Failed Step: {STEP}\nError: {ERROR}",
            "updated": "2026-10-02T10:00:00Z", "resolutiondate": "2026-10-01T12:00:00Z",
            "comment": {"comments": [self.good], "total": 1}}}

    def ingest(self):
        with patch.object(self.plugin, "_iter_search", return_value=iter([copy.deepcopy(self.issue)])), \
                patch.object(plugins, "HistoryIndex") as index:
            result = self.plugin.ingest()
        return result, index

    def test_both_paths_choose_same_fix_and_ignore_activity_placeholder_and_late_edits(self):
        rejected = ["This will now be automatically closed. Create a new ticket.",
                    "Update from Salesforce: PR_Error_Description__c: Update plan status",
                    "|Solution applied|Completed the step|", "FA-SUGGESTION " + BODY]
        comments = [self.good, *[{"id": str(i), "body": body, "created": "2026-10-02T10:00:00Z"}
                                for i, body in enumerate(rejected)],
                    {"id": "late", "body": "Delete the account in Salesforce", "created": "2026-10-01T10:00:00Z",
                     "updated": "2026-10-20T10:00:00Z"}]
        self.issue["fields"]["comment"] = {"comments": comments, "total": len(comments)}
        self.ingest()
        with patch.object(self.plugin, "_request", return_value=self.issue):
            rovo = self.plugin.fetch_resolution_candidate("SAC-100")
        local = storage.source_document("SAC-100")
        self.assertEqual(rovo["comment"], local["body"])
        self.assertEqual(rovo["workaround_text"], BODY)
        self.assertEqual(rovo["order_type"], "Change order")
        self.assertEqual(rovo["order_type"], local["metadata"]["order_type"])
        self.assertEqual(rovo["source_tier"], storage.source_tier("ticket", "SAC-100"))

    def test_assignee_free_form_resolution_is_used_when_no_labelled_resolution_exists(self):
        fields = copy.deepcopy(self.issue["fields"])
        fields["assignee"] = {"accountId": "resolver"}
        fields["status"] = {"name": "Resolved"}
        fields["comment"] = {"comments": [
            {"id": "other", "body": BODY, "author": {"accountId": "other"},
             "created": "2026-10-01T10:00:00Z"},
            {"id": "assignee", "body": "Update the enrollment ID in Salesforce; retry the failed step.",
             "author": {"accountId": "resolver"}, "created": "2026-10-01T11:00:00Z"},
        ]}
        selected = plugins._select_resolution_comment(
            fields, fields["comment"]["comments"], STEP, ERROR)
        self.assertEqual(selected["comment_id"], "assignee")
        self.assertEqual(selected["selection_reason"], "assignee_authored_fallback")
        self.assertEqual(selected["tier"], "high")

    def test_cancelled_ticket_resolution_comment_is_excluded(self):
        issue = copy.deepcopy(self.issue)
        issue["fields"]["status"] = {"name": "Cancelled"}
        with patch.object(self.plugin, "_request", return_value=issue):
            self.assertIsNone(self.plugin.fetch_resolution_candidate("SAC-100"))
        selected = plugins._select_resolution_comment(
            issue["fields"], [self.good], STEP, ERROR)
        self.assertEqual(selected["selection_reason"], "excluded_cancelled_ticket")

    def test_cancelled_ticket_keeps_labelled_human_diagnosis_at_medium(self):
        fields = {"status": {"name": "Cancelled"}, "assignee": {"accountId": "a"}}
        nokia = ("Hi, @Team\n\nMSISDN Involved: 55500000016\n\nError Message: Provisioning failed\n\n"
                 "Order Failed: ChangeImsi\n\n"
                 "Cause: For this issue we need to reprovision the PDMSISDN and CDMSISDN.\n\n"
                 "System: EDA\n\nCategory: Data Deconciliation\n\n"
                 "Customer Action: Please request for a reprovision of the PD line.\n\n"
                 "Nokia action: Orders and line reviewed.\n\n* JT")
        comments = [
            {"id": "bot", "body": "Suggested workaround FA-SUGGESTION", "created": "2026-10-27T15:00:00Z"},
            {"id": "nokia", "body": nokia, "author": {"accountId": "nokia"}, "created": "2026-10-27T21:05:00Z"},
            {"id": "sac", "body": "The order was cancelled or removed.", "author": {"displayName": "SAC BOT"},
             "created": "2026-10-28T13:48:00Z"}]
        selected = plugins._select_resolution_comment(fields, comments, "Nokia IMSI Changeover PD DESIM",
                                                      "2001 FORMAT ERROR")
        self.assertEqual(selected["selection_reason"], "cancelled_ticket_diagnosis")
        self.assertEqual(selected["comment_id"], "nokia")
        self.assertEqual(selected["tier"], "medium")
        self.assertIn(plugins.CANCELLED_DIAGNOSIS_REASON, selected["reasons"])
        self.assertIn("reprovision the PDMSISDN and CDMSISDN", selected["body"])
        self.assertEqual(selected["body"],
                         "Cause: For this issue we need to reprovision the PDMSISDN and CDMSISDN.\n"
                         "Customer Action: Please request for a reprovision of the PD line.")
        evidence = quality.resolution_evidence(selected["body"])
        self.assertEqual(evidence.count("Please request for a reprovision"), 1)

    def test_cancelled_ticket_without_cause_and_action_stays_excluded(self):
        fields = {"status": {"name": "Cancelled"}}
        for body in ("Order cancelled by the customer.", "Cause: duplicate order\nCustomer Action: NA",
                     "Customer Action: Please request a reprovision of the PD line."):
            selected = plugins._select_resolution_comment(
                fields, [{"id": "1", "body": body, "author": {"accountId": "x"},
                          "created": "2026-10-27T21:05:00Z"}], STEP, ERROR)
            self.assertEqual(selected["selection_reason"], "excluded_cancelled_ticket", body)
            self.assertEqual(selected["cancelled_policy"], plugins.CANCELLED_TICKET_POLICY)

    def test_nokia_processing_node_does_not_change_the_failure(self):
        error = ("Provisioning failed during rollback due to error  2001  FORMAT ERROR - "
                 "[Processed by PG Node: prmiedapg01-{}] in task CreateSetCombinedMMTelSubscription.")
        step = "Nokia IMSI Changeover PD DESIM for SES"
        self.assertTrue(quality.same_failure(step, error.format(3), {"step": step, "error": error.format(2)}))
        self.assertFalse(quality.same_failure(step, error.format(3), {
            "step": step, "error": error.format(2).replace("2001", "2002")}))

    def test_newer_strong_assignee_comment_supersedes_older_labelled_resolution(self):
        fields = copy.deepcopy(self.issue["fields"])
        fields["assignee"] = {"accountId": "resolver"}
        fields["status"] = {"name": "Closed"}
        comments = [
            {"id": "assignee", "body": BODY, "author": {"accountId": "resolver"},
             "created": "2026-10-01T11:00:00Z"},
            {"id": "labelled", "body": "|Solution applied|" + BODY + "|",
             "author": {"accountId": "other"}, "created": "2026-10-01T10:00:00Z"},
        ]
        selected = plugins._select_resolution_comment(fields, comments, STEP, ERROR)
        self.assertEqual(selected["comment_id"], "assignee")
        self.assertEqual(selected["selection_reason"], "assignee_authored_fallback")
        self.assertEqual(selected["tier"], "high")

    def test_newer_strong_resolution_creates_current_version_and_supersedes_old(self):
        self.ingest()
        original = self.issue["fields"]["comment"]["comments"][0]
        updated = {**original, "id": "new-resolution",
                   "body": "|Solution applied|Reset the enrollment ID in Salesforce; Retry the failed step.|",
                   "created": "2026-10-03T10:00:00Z"}
        self.issue["fields"]["comment"] = {"comments": [original, updated], "total": 2}
        self.issue["fields"]["updated"] = "2026-10-04T10:00:00Z"
        self.ingest()
        rows = storage.workaround_rows(step=STEP, error=ERROR)
        versions = rows[0]["versions"]
        self.assertEqual(len(versions), 2)
        self.assertEqual({version["status"] for version in versions}, {"current", "superseded"})
        current = next(version for version in versions if version["status"] == "current")
        self.assertIn("Reset the enrollment ID", current["body"])

    def test_unchanged_issue_is_reassessed_when_policy_version_changes(self):
        self.ingest()
        old = storage.source_document("SAC-100")
        old["metadata"].pop("source_policy_version")
        old["content_hash"] = "pre-policy-content-hash"
        storage.upsert_document(old, "high", [])
        result, index = self.ingest()
        self.assertEqual(result["skipped"], 0)
        index.return_value.upsert_many.assert_called_once()
        self.assertEqual(storage.source_document("SAC-100")["metadata"]["source_policy_version"],
                         quality.SOURCE_POLICY_VERSION)

    def test_ingestion_counts_distinguish_new_unchanged_and_updated_tickets(self):
        first, _ = self.ingest()
        self.assertEqual((first['new_documents'], first['updated_documents'], first['removed_documents']), (1, 0, 0))
        again, _ = self.ingest()
        self.assertEqual((again['new_documents'], again['updated_documents'], again['skipped']), (0, 0, 1))
        self.issue['fields']['updated'] = '2026-10-03T10:00:00Z'
        self.issue['fields']['comment']['comments'][0]['body'] = '|Solution applied|Reset the enrollment status in Salesforce; Retry the failed step|'
        updated, _ = self.ingest()
        self.assertEqual((updated['new_documents'], updated['updated_documents'], updated['removed_documents']), (0, 1, 0))
        self.assertEqual(storage.latest_ingestion()['updated_documents'], 1)
        self.assertEqual(self.ingest()[0]["skipped"], 1)

    def test_a_successful_rovo_rejection_cannot_reintroduce_stale_local_evidence(self):
        local = {"candidates": [source()], "query_step": STEP, "query_error": ERROR}
        with patch.object(plugins, "config_value", return_value="rovo"), \
                patch.object(plugins.HistoryIndex, "search", return_value=local), \
                patch("falloutassist_next.rovo.semantic_issue_keys", return_value=["SAC-100"]), \
                patch.object(self.plugin, "fetch_resolution_candidate", return_value=None):
            self.assertEqual(self.plugin.search_history("query", 5, .7)["candidates"], [])

    def test_rovo_network_failure_still_allows_local_evidence_fallback(self):
        local = {"candidates": [source()], "query_step": STEP, "query_error": ERROR}
        with patch.object(plugins, "config_value", return_value="rovo"), \
                patch.object(plugins.HistoryIndex, "search", return_value=local), \
                patch("falloutassist_next.rovo.semantic_issue_keys", return_value=["SAC-100"]), \
                patch.object(self.plugin, "fetch_resolution_candidate", side_effect=TimeoutError):
            result = self.plugin.search_history("query", 5, .7)
        self.assertEqual(result["candidates"][0]["key"], "SAC-100")
        self.assertIn("rovo_fetch", result["retrieval_failures"])


if __name__ == "__main__":
    unittest.main()
