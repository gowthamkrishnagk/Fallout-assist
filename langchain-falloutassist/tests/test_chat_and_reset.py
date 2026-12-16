"""Operator chat records its tool calls; Jira clear-and-reingest is guarded."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from falloutassist_next import chat, service, storage, web
from auth_helper import sign_in


class ToolCallingFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*messages):
    return ToolCallingFake(messages=iter(messages))


class Isolated(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        original, path = storage.connect, Path(temporary.name) / "chat.sqlite3"
        for target in (patch.object(storage, "database_backend", return_value="sqlite"),
                       patch.object(storage, "connect", side_effect=lambda: original(path)),
                       patch.dict(os.environ, {"SESSION_SECRET": "isolated-chat-test-secret"})):
            target.start()
            self.addCleanup(target.stop)
        storage.initialize()


class ChatTests(Isolated):
    def test_tool_calls_are_recorded_and_citations_checked_against_tool_output(self):
        found = {"candidates": [{"key": "SAC-100", "score": 0.91, "step": "Activate plan",
                                 "error": "E5062", "comment": "Re-trigger activation after fixing the field"}]}
        model = scripted(
            AIMessage(content="", tool_calls=[{"name": "search_jira_history", "args": {"query": "E5062"}, "id": "t1"}]),
            AIMessage(content="Re-trigger activation after fixing the field [SAC-100]. Also seen in [SAC-999]."))
        with patch("falloutassist_next.history.HistoryIndex.search", return_value=found):
            result = chat.answer([{"role": "user", "content": "How was E5062 fixed?"}], "tester", model=model)
        self.assertEqual([call["name"] for call in result["tool_calls"]], ["search_jira_history"])
        call = result["tool_calls"][0]
        self.assertEqual((call["status"], call["result_count"]), ("ok", 1))
        self.assertEqual(call["arguments"]["query"], "E5062")
        self.assertIsInstance(call["elapsed_ms"], int)
        self.assertEqual(result["citations"], ["SAC-100"])
        self.assertEqual(result["uncited_keys"], ["SAC-999"])  # named but never returned by a tool
        self.assertEqual(storage.recent_audit(1)[0]["action"], "chat_answered")
        self.assertEqual(result["prompt"]["system"], chat.SYSTEM_PROMPT)
        self.assertEqual(result["prompt"]["messages_sent"], 1)
        self.assertIn("search_jira_history", result["prompt"]["tools"])

    def test_run_trace_records_model_and_tool_steps(self):
        found = {"candidates": [{"key": "SAC-100", "score": 0.9, "step": "s", "error": "e", "comment": "fix"}]}
        model = scripted(
            AIMessage(content="", tool_calls=[{"name": "search_jira_history", "args": {"query": "E1"}, "id": "t1"}]),
            AIMessage(content="Fixed by re-trigger [SAC-100]."))
        with patch("falloutassist_next.history.HistoryIndex.search", return_value=found):
            result = chat.answer([{"role": "user", "content": "E1?"}], "tester", model=model)
        kinds = {(span["kind"], span["name"]) for span in result["trace"]}
        self.assertIn(("tool", "search_jira_history"), kinds)
        self.assertGreaterEqual(sum(span["kind"] == "model" for span in result["trace"]), 2)
        self.assertTrue(all(span["status"] == "ok" for span in result["trace"]))
        self.assertEqual(result["usage"]["tool_calls"], 1)
        tool = next(span for span in result["trace"] if span["kind"] == "tool")
        self.assertIn("SAC-100", tool["output"])
        ids = [span["id"] for span in result["trace"]]
        self.assertEqual(len(ids), len(set(ids)))                 # each step once
        spans = {span["id"]: span for span in result["trace"]}
        for span in result["trace"]:                               # children start within their parent
            parent = spans.get(span["parent"])
            if parent:
                self.assertGreaterEqual(span["start_ms"], parent["start_ms"])

    def test_chat_follows_synapt_mode(self):
        from falloutassist_next import synapt
        for mode, expected in (("off", ["search_jira_history"]), ("fallback", ["search_jira_history", "search_synapt"]),
                               ("only", ["search_synapt"])):
            with self.subTest(mode=mode):
                storage.update_settings({"synapt_mode": mode if mode != "off" else "fallback"}, "tester")
                with patch.object(synapt, "configured", return_value=mode != "off"):
                    self.assertEqual(chat.synapt_mode(), mode)
                    names = [t.name for t in chat._tools([], chat.synapt_mode())]
                self.assertEqual([n for n in names if n.startswith("search_")], expected)

    def test_synapt_only_tool_falls_back_to_local_search(self):
        from falloutassist_next import synapt
        tools = {t.name: t for t in chat._tools([], "only")}
        local = [{"key": "SAC-100", "score": 0.9, "failed_step": "s", "error": "e", "resolution_snippet": "fix"}]
        with patch.object(synapt, "verified_workarounds", side_effect=synapt.SynaptUnavailable("down")), \
                patch.object(chat, "_local_search", return_value=local):
            out = tools["search_synapt"].invoke({"failed_step": "Activate", "error": "E1"})
        self.assertIn("safety net", out)
        self.assertIn("SAC-100", out)
        self.assertIn('"synapt_status": "error"', out)
        self.assertIn("could not be reached (SynaptUnavailable)", out)

    def test_safety_net_sends_a_labelled_failure_query_with_ids_unmasked(self):
        from falloutassist_next import synapt
        tools = {t.name: t for t in chat._tools([], "only")}
        found = {"status": "no_match", "matches": [], "rejected": []}
        with patch.object(synapt, "verified_workarounds", return_value=found) as verify, \
                patch.object(chat, "_local_search", return_value=[]) as local:
            tools["search_synapt"].invoke({"failed_step": "Nokia Create(Block) Line Prepaid",
                                           "error": "Reservation with reservationId [NUMBER],reservation not found"})
        expected = ("Failed Step: Nokia Create(Block) Line Prepaid\n"
                    "Error: Reservation with reservationId  instanceid ,reservation not found")
        self.assertEqual(verify.call_args.args[0], expected)
        self.assertEqual(local.call_args.args[0], expected)

    def test_find_workarounds_ignores_other_tickets_ids(self):
        step = "Nokia Create(Block) Line Prepaid"
        stored = "Provisioning rolled back due to error REST910-General error: Reservation with reservationId {},reservation not found in task AssignMsisdn"
        for key, ident in (("SAC-1", "19395550106"), ("SAC-2", "19395550105")):
            storage.upsert_document({"source_key": key, "source_type": "ticket", "issue_updated": "x", "summary": "s",
                                     "step": step, "error": stored.format(ident), "body": "b", "url": "u",
                                     "content_hash": key}, "high", [])
            storage.record_workaround({"source_key": key, "step": step, "error": stored.format(ident),
                                       "workaround_text": f"Retried the step as suggested by Nokia ({key})"})
        storage.record_workaround({"source_key": "SAC-3", "step": step, "error": "MSISDN already defined",
                                   "workaround_text": "Deleted the MSISDN in Nokia and retried the step"})
        tools = {t.name: t for t in chat._tools([], "only")}
        out = json.loads(tools["find_workarounds"].invoke(
            {"failed_step": step, "error": stored.format("[NUMBER]")}))
        self.assertEqual(sorted(w["current_version"]["evidence"][0] for w in out), ["SAC-1", "SAC-2"])
        self.assertEqual({w["match"] for w in out}, {"same"})

    def test_synapt_only_tool_does_not_call_a_no_match_an_outage(self):
        from falloutassist_next import synapt
        tools = {t.name: t for t in chat._tools([], "only")}
        found = {"status": "no_match", "matches": [],
                 "rejected": [{"key": "SAC-1", "step": "x", "error": "y", "reason": "different failed step"}] * 5}
        with patch.object(synapt, "verified_workarounds", return_value=found), \
                patch.object(chat, "_local_search", return_value=[]):
            out = tools["search_synapt"].invoke({"failed_step": "Activate", "error": "E1"})
        self.assertIn('"synapt_status": "no_same_failure"', out)
        self.assertIn("Synapt answered, but none of its 5 passage(s) is the same failure", out)
        self.assertNotIn("unavailable", out)

    def test_tool_failure_is_reported_not_raised(self):
        model = scripted(
            AIMessage(content="", tool_calls=[{"name": "read_source", "args": {"source_key": "SAC-1"}, "id": "t1"}]),
            AIMessage(content="I could not read that source."))
        with patch.object(storage, "source_detail", side_effect=RuntimeError("db down")):
            result = chat.answer([{"role": "user", "content": "Read SAC-1"}], "tester", model=model)
        self.assertEqual(result["tool_calls"][0]["status"], "error")
        self.assertNotIn("db down", str(result))

    def test_message_validation(self):
        for bad in ([], [{"role": "assistant", "content": "hi"}], [{"role": "system", "content": "x"}]):
            with self.assertRaises(ValueError):
                chat.answer(bad, "tester", model=scripted(AIMessage(content="x")))

    def test_chat_endpoint_requires_sign_in_and_allows_viewers(self):
        with TestClient(web.app) as client:
            csrf = client.get("/api/session").json()["csrf"]
            self.assertEqual(client.post("/api/chat", json={}, headers={"x-csrf-token": csrf}).status_code, 401)
            sign_in(client)
            client.post("/api/auth/logout", headers={"x-csrf-token": client.get("/api/session").json()["csrf"]})
            headers = sign_in(client, "viewer1", "abcd", role="viewer")
            with patch.object(chat, "answer", return_value={"answer": "ok", "tool_calls": []}) as answer:
                response = client.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]},
                                       headers=headers)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(answer.call_args.args[1], "viewer1")


class ClearAndReingestTests(Isolated):
    def seed(self):
        storage.upsert_document({"source_key": "SAC-1", "source_type": "ticket", "issue_updated": "x",
                                 "summary": "s", "step": "Activate", "error": "E1", "body": "fix it",
                                 "url": "", "order_reason": "", "workaround_text": "", "metadata": {},
                                 "content_hash": "h"}, "high", ["test"])

    def test_clear_removes_only_jira_tickets(self):
        self.seed()
        self.assertEqual(storage.clear_jira_history("tester"), 1)
        self.assertEqual(storage.all_document_keys("ticket"), [])
        self.assertEqual(storage.recent_audit(1)[0]["action"], "jira_history_cleared")

    def test_reingest_refuses_when_history_jql_returns_nothing(self):
        self.seed()
        jira = Mock()
        jira.test_jql.return_value = {"total": 0, "sample_keys": []}
        with patch.object(service, "_jira", return_value=jira), \
                patch.object(service, "jira_ingest_jql", return_value="project = X"):
            with self.assertRaises(ValueError):
                service.clear_and_reingest("tester")
        self.assertEqual(storage.all_document_keys("ticket"), ["SAC-1"])  # nothing cleared
        jira.ingest.assert_not_called()

    def test_reingest_clears_then_runs_a_full_ingest(self):
        self.seed()
        jira = Mock()
        jira.test_jql.return_value = {"total": 3, "sample_keys": ["SAC-2"]}
        jira.ingest.return_value = {"ok": True, "fetched": 3, "indexed": 3}
        with patch.object(service, "_jira", return_value=jira), \
                patch.object(service, "jira_ingest_jql", return_value="project = X"), \
                patch("falloutassist_next.history.HistoryIndex.reset") as reset:
            result = service.clear_and_reingest("tester")
        reset.assert_called_once()
        self.assertEqual(jira.ingest.call_args.args[2], True)
        self.assertEqual(result["cleared_documents"], 1)
        self.assertEqual(storage.all_document_keys("ticket"), [])

    def test_endpoint_needs_admin_and_explicit_confirmation(self):
        with TestClient(web.app) as client:
            headers = sign_in(client)
            self.assertEqual(client.post("/api/ingest/reset", json={}, headers=headers).status_code, 400)
            with patch.object(web, "clear_and_reingest", return_value={"ok": True, "cleared_documents": 4}):
                response = client.post("/api/ingest/reset", json={"confirm": "CLEAR"}, headers=headers)
            self.assertEqual(response.json()["cleared_documents"], 4)


if __name__ == "__main__":
    unittest.main()
