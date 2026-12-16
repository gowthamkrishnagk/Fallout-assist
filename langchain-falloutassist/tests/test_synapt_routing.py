"""Synapt retrieval inside the compiled investigation graph (Synapt and Jira mocked)."""

import unittest
from unittest.mock import patch

from falloutassist_next import synapt, workflow
import test_routing                      # module import: keeps its tests out of this file
from test_routing import source


def found(*keys, status="match"):
    return {"status": status, "query": {}, "rejected": [{"key": "SAC-777", "reason": "different error code"}],
            "matches": [{"key": key} for key in keys]}


class SynaptRoutingTests(unittest.TestCase):
    # Same harness as the routing tests: real graph, sqlite storage, mocked Jira/LLM.
    setUp = test_routing.RoutingTests.setUp
    remote = test_routing.RoutingTests.remote

    def enable(self, result=None, side_effect=None, configured=True):
        self.verified = patch.object(synapt, "verified_workarounds",
                                     return_value=result, side_effect=side_effect).start()
        self.addCleanup(patch.stopall)
        patch.object(workflow, "_synapt_configured", return_value=configured).start()
        self.jira.fetch_resolution_candidate.side_effect = lambda key: source(key, score=0, retrieval_origins=[])

    def invoke(self, mode="always", **changes):
        from falloutassist_next.config import DEFAULTS
        from uuid import uuid4
        state = {"id": uuid4().hex, "issue_key": "SAC-999", "actor": "tester",
                 "publish_requested": False, "local_only": False,
                 "settings": {**DEFAULTS, "rovo_mcp_always_search": True, "synapt_mode": mode,
                              "publish_enabled": False, "dry_run": True,
                              "public_base_url": "https://falloutassist.example"}, **changes}
        return workflow.GRAPH.invoke(state, config={"recursion_limit": 40})

    def events(self, result):
        return {row["stage"]: row for row in result["retrieval_route"]}

    def test_off_never_calls_synapt(self):
        self.enable(found("SAC-300"))
        result = self.invoke(mode="off")
        self.verified.assert_not_called()
        self.assertNotIn("synapt", self.events(result))

    def test_fallback_is_the_default_and_skips_synapt_when_evidence_is_strong(self):
        from falloutassist_next.config import DEFAULTS
        self.assertEqual(DEFAULTS["synapt_mode"], "fallback")
        self.enable(found("SAC-300"))
        result = self.invoke(mode="fallback")
        self.verified.assert_not_called()
        self.assertEqual(result["tier"], "high")
        self.assertNotIn("synapt", self.events(result))

    def test_fallback_searches_synapt_once_when_evidence_is_insufficient(self):
        self.enable(found("SAC-300"))
        self.jira.search_local_history.return_value["candidates"] = []
        result = self.invoke(mode="fallback")
        self.verified.assert_called_once()
        events = self.events(result)
        self.assertEqual(events["synapt"]["status"], "success")
        self.assertIn("synapt_reranker", events)
        self.assertIn("synapt_evidence", events)
        self.assertEqual(result["pool_candidates"][0]["retrieval_origins"], ["synapt"])
        stages = [row["stage"] for row in result["retrieval_route"]]
        self.assertLess(stages.index("combined_evidence"), stages.index("synapt"))

    def test_synapt_only_skips_local_and_rovo(self):
        self.enable(found("SAC-300"))
        result = self.invoke(mode="only")
        self.jira.search_local_history.assert_not_called()
        self.jira.search_rovo_candidates.assert_not_called()
        self.verified.assert_called_once()
        self.assertEqual(self.events(result)["local_search"]["status"], "skipped")
        self.assertEqual([c["key"] for c in result["pool_candidates"]], ["SAC-300"])

    def test_synapt_only_falls_back_to_local_when_synapt_is_down(self):
        self.enable(side_effect=synapt.SynaptUnavailable("down"))
        result = self.invoke(mode="only")
        self.jira.search_local_history.assert_called_once()
        self.jira.search_rovo_candidates.assert_not_called()
        self.assertEqual(result["search_status"], {"local": "success", "synapt": "unavailable"})
        local_events = [row for row in result["retrieval_route"] if row["stage"] == "local_search"]
        self.assertEqual([row["status"] for row in local_events], ["skipped", "success"])
        self.assertIn("safety net", local_events[-1]["reason"])
        self.assertEqual(result["tier"], "high")

    def test_synapt_only_falls_back_to_local_when_synapt_finds_nothing(self):
        self.enable(found())
        result = self.invoke(mode="only")
        self.jira.search_local_history.assert_called_once()
        self.assertIn("SAC-100", {c["key"] for c in result["pool_candidates"]})

    def test_a_matching_sop_does_not_stop_the_search_for_past_tickets(self):
        self.enable(found())
        sop = source("DOC:" + "a" * 32 + ":1", type="doc", score=.6)
        with patch.object(workflow, "sop_candidates", return_value=[sop]):
            result = self.invoke(mode="only")
        self.jira.search_local_history.assert_called_once()
        self.assertIn("SAC-100", {c["key"] for c in result["pool_candidates"]})

    def test_finding_nothing_is_not_called_an_outage(self):
        self.enable(found())
        self.jira.search_local_history.return_value["candidates"] = []
        result = self.invoke(mode="only")
        self.assertEqual(result["assessment"]["outcome"], "no_matches")

    def test_invalid_mode_is_rejected(self):
        from falloutassist_next.config import validated_settings
        with self.assertRaises(ValueError):
            validated_settings({"synapt_mode": "sometimes"})

    def test_not_configured_never_calls_synapt(self):
        self.enable(found("SAC-300"), configured=False)
        self.invoke()
        self.verified.assert_not_called()

    def test_verified_key_is_rehydrated_from_jira_and_reranked(self):
        self.enable(found("SAC-300"))
        result = self.invoke()
        self.verified.assert_called_once()
        self.assertEqual(self.verified.call_args.kwargs["context"]["order_type"], "")
        self.jira.fetch_resolution_candidate.assert_any_call("SAC-300")
        pool = {c["key"]: c for c in result["pool_candidates"]}
        self.assertIn("SAC-300", pool)
        self.assertEqual(pool["SAC-300"]["retrieval_origins"], ["synapt"])
        self.rerank.assert_called_once()                      # one combined rerank, as before
        ranked = {c["key"] for c in self.rerank.call_args.args[1]}
        self.assertIn("SAC-300", ranked)
        event = self.events(result)["synapt"]
        self.assertEqual((event["status"], event["candidate_count"]), ("success", 1))
        self.assertIn("1 rejected", event["reason"])
        self.assertEqual(result["search_status"]["synapt"], "success")

    def test_same_ticket_from_rovo_and_synapt_is_one_candidate(self):
        self.enable(found("SAC-300"))
        self.remote([source("SAC-300", retrieval_origins=["rovo"])])
        result = self.invoke()
        rows = [c for c in result["pool_candidates"] if c["key"] == "SAC-300"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["retrieval_origins"], ["rovo", "synapt"])

    def test_current_and_rejected_tickets_are_never_fetched(self):
        self.enable(found("SAC-999", "SAC-301"))
        self.invoke()
        fetched = [call.args[0] for call in self.jira.fetch_resolution_candidate.call_args_list]
        self.assertNotIn("SAC-999", fetched)
        self.assertIn("SAC-301", fetched)

    def test_jira_low_tier_resolution_is_dropped(self):
        self.enable(found("SAC-300"))
        self.jira.fetch_resolution_candidate.side_effect = lambda key: None
        result = self.invoke()
        self.assertNotIn("SAC-300", {c["key"] for c in result["pool_candidates"]})
        self.assertEqual(self.events(result)["synapt"]["candidate_count"], 0)

    def test_synapt_outage_keeps_local_evidence(self):
        self.enable(side_effect=synapt.SynaptUnavailable("down"))
        result = self.invoke()
        self.assertEqual(result["search_status"]["synapt"], "unavailable")
        self.assertEqual(result["tier"], "high")
        self.assertFalse(result["review_required"])

    def test_ticket_without_signature_is_reported_not_guessed(self):
        self.enable(found(status="unstructured_query"))
        result = self.invoke()
        self.assertEqual(self.events(result)["synapt"]["status"], "no_signature")
        self.jira.fetch_resolution_candidate.assert_not_called()

    def test_local_only_skips_synapt(self):
        self.enable(found("SAC-300"))
        self.invoke(local_only=True)
        self.verified.assert_not_called()

    def test_synapt_without_rovo_runs(self):
        self.enable(found("SAC-300"))
        with patch.object(workflow, "config_value", return_value="local"):
            result = self.invoke()
        self.verified.assert_called_once()
        self.jira.search_rovo_candidates.assert_not_called()
        self.assertEqual(result["search_status"]["mcp"], "skipped")
        self.assertIn("SAC-300", {c["key"] for c in result["pool_candidates"]})


if __name__ == "__main__":
    unittest.main()
