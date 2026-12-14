"""Recall, token coverage, source identity and bounded remote-fallback regressions."""

import json
import re
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from threading import BoundedSemaphore
from time import perf_counter
from unittest.mock import patch

from langchain_core.documents import Document

from falloutassist_next import history, plugins, retrieval_pool, storage
from falloutassist_next.embedding_text import EmbeddingWindow
from falloutassist_next.retrieval_evaluation import evaluate, load_cases


class CharacterTokenizer:
    """Small deterministic tokenizer: punctuation and technical identifiers cost tokens too."""
    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(match.start(), match.end()) for match in re.finditer(r"\S", text)]}

    def encode(self, text, **kwargs):
        return [1] * (len(re.findall(r"\S", text)) + (2 if kwargs.get("add_special_tokens") else 0))


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.window = EmbeddingWindow(CharacterTokenizer(), 128)

    def test_every_vector_fits_and_the_final_instruction_is_represented(self):
        text = "Update ProductID=old-plan only if account is suspended.\n" * 50 + "TAIL_FIX"
        pieces = self.window.passages(text, "Failed Step: Cancel addon")
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(self.window.count(piece) <= 128 for piece in pieces))
        self.assertIn("TAIL_FIX", pieces[-1])
        self.assertTrue(any("ProductID=old-plan" in piece for piece in pieces))

    def staged_store(self, store):
        """Mock store whose generation lookup returns what was written (completeness check)."""
        store.return_value.embeddings.embed_documents.side_effect = lambda texts: [[0.0]] * len(texts)
        written = lambda: [i for call in store.return_value._collection.upsert.call_args_list for i in call.kwargs["ids"]]
        store.return_value.get.side_effect = lambda where=None, include=None: {
            "ids": written() if "$and" in (where or {}) else [], "metadatas": []}

    def test_upsert_preserves_sources_and_embeds_resolution_tail(self):
        item = {"source_key": "DEMO-1", "source_type": "ticket", "step": "Cancel addon",
                "error": "14047 | Invalid plan", "summary": "Cancellation failed",
                "body": "Check the account and its plan. " * 40 + "TAIL_FIX"}
        with patch.object(history, "_embedding_window", return_value=self.window),                 patch.object(history, "_store") as store,                 patch.object(history.storage, "activate_vector_generation", return_value="") as activate,                 patch.object(history.storage, "retired_generations", return_value=set()),                 patch.object(history.storage, "forget_retired_generations"):
            self.staged_store(store)
            history.HistoryIndex().upsert_many([item])
        writes = store.return_value._collection.upsert.call_args_list
        texts = [text for call in writes for text in call.kwargs["documents"]]
        metadata = [meta for call in writes for meta in call.kwargs["metadatas"]]
        self.assertTrue(all(meta["source_key"] == "DEMO-1" for meta in metadata))
        self.assertTrue(all(self.window.count(text) <= 128 for text in texts))
        self.assertTrue(any("TAIL_FIX" in text for text in texts))
        self.assertEqual({meta["vector_leg"] for meta in metadata},
                         {"step", "error", "failure", "resolution"})
        self.assertEqual(len({meta["generation"] for meta in metadata}), 1)
        activate.assert_called_once_with("DEMO-1", metadata[0]["generation"])

    def test_lost_lease_after_slow_embedding_prevents_activation(self):
        item = {"source_key": "DEMO-1", "source_type": "ticket", "step": "Cancel addon",
                "error": "14047 | Invalid plan", "body": "Update the plan status and retry the step."}
        calls = []
        def guard():
            calls.append(1)
            if len(calls) > 1:  # Ownership lapses while the batch was being embedded.
                raise RuntimeError("lease lost")
        with patch.object(history, "_embedding_window", return_value=self.window),                 patch.object(history, "_store") as store,                 patch.object(history.storage, "activate_vector_generation") as activate:
            self.staged_store(store)
            with self.assertRaises(RuntimeError):
                history.HistoryIndex().upsert_many([item], guard=guard)
        # Staged vectors may be written, but they never become searchable and nothing is deleted.
        activate.assert_not_called()
        store.return_value.delete.assert_not_called()

    def test_delete_deactivates_then_removes_every_vector_for_a_source(self):
        with patch.object(history, "_store") as store,                 patch.object(history.storage, "activate_vector_generation", return_value="") as activate,                 patch.object(history.storage, "retired_generations", return_value=set()),                 patch.object(history.storage, "forget_retired_generations"):
            store.return_value.get.return_value = {"ids": ["DEMO-1::a", "DEMO-1::b"], "metadatas": [{}, {}]}
            history.HistoryIndex().delete_many(["DEMO-1"])
        activate.assert_called_once_with("DEMO-1", history.storage.NO_GENERATION)
        store.return_value.delete.assert_called_once_with(ids=["DEMO-1::a", "DEMO-1::b"])


class StoredRetrievalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        original_connect = storage.connect
        for target in (patch.object(storage, "database_backend", return_value="sqlite"),
                       patch.object(storage, "connect", side_effect=lambda: original_connect(self.directory / "test.sqlite3"))):
            target.start()
            self.addCleanup(target.stop)
        storage.initialize()

    def add_source(self, key, error="14047", body="Update the plan identifier and retry the failed step."):
        storage.upsert_document({"source_key": key, "source_type": "ticket", "summary": "Case",
                                 "step": "Cancel addon", "error": error, "body": body,
                                 "url": "https://example.invalid/" + key, "content_hash": key,
                                 "issue_updated": "2026-01-01", "metadata": {}}, "medium", [])

    def test_long_step_cannot_push_error_code_out_of_keyword_query(self):
        self.add_source("DEMO-1")
        query = " ".join(f"irrelevant{i}" for i in range(50)) + " 14047"
        self.assertEqual(storage.lexical_keys(query, 5, error="14047"), ["DEMO-1"])

    def test_repeated_words_do_not_exhaust_unique_term_budget(self):
        self.add_source("DEMO-1", error="specialfailure")
        self.assertEqual(storage.lexical_keys("cancel " * 40 + "specialfailure", 5), ["DEMO-1"])

    def test_error_field_has_more_weight_than_same_word_in_body(self):
        self.add_source("DEMO-1", error="14047", body="Ordinary resolution text")
        self.add_source("DEMO-2", error="Other", body="Ordinary resolution 14047")
        self.assertEqual(storage.lexical_keys("14047", 5, error="14047")[0], "DEMO-1")

    def test_duplicate_vector_passages_cannot_vote_twice_in_rrf(self):
        self.add_source("DEMO-1")
        self.add_source("DEMO-2")
        first = Document(page_content="", metadata={"source_key": "DEMO-1"})
        second = Document(page_content="", metadata={"source_key": "DEMO-2"})
        with patch.object(history, "_store") as store, patch.object(history, "_embedding_window"), \
                patch.object(storage, "lexical_keys", return_value=["DEMO-2", "DEMO-1"]):
            store.return_value.similarity_search_with_score.return_value = [(first, .1), (first, .2), (second, .15)]
            result = history.HistoryIndex().search("Step: Cancel addon\nError: 14047", 5, .7, set())
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual({row["retrieval_score"] for row in result["candidates"]}, {1.0})

    def test_different_explicit_error_codes_still_get_rejected(self):
        self.add_source("DEMO-1", error="5062")
        with patch.object(history, "_store") as store, patch.object(history, "_embedding_window"):
            store.return_value.similarity_search_with_score.return_value = [
                (Document(page_content="", metadata={"source_key": "DEMO-1"}), .01)]
            result = history.HistoryIndex().search("Step: Cancel addon\nError: 14047", 5, .7, set())
        self.assertEqual(result["candidates"], [])

    def test_versioned_index_uses_separate_step_and_error_queries(self):
        self.add_source("DEMO-1")
        storage.set_state("embedding_index_version", history.EMBEDDING_INDEX_VERSION)
        with patch.object(history, "_store") as store, patch.object(history, "_embedding_window"):
            store.return_value.similarity_search_with_score.side_effect = [
                [(Document(page_content="", metadata={"source_key": "DEMO-1", "vector_leg": "step"}), .1)],
                [(Document(page_content="", metadata={"source_key": "DEMO-1", "vector_leg": "error"}), .2)]]
            result = history.HistoryIndex().search("Step: Cancel addon\nError: 14047", 5, .7, set())
            filters = [call.kwargs["filter"] for call in store.return_value.similarity_search_with_score.call_args_list]
        self.assertEqual(filters, [{"vector_leg": "step"}, {"vector_leg": "error"}])
        self.assertEqual(result["candidates"][0]["key"], "DEMO-1")

    def local_result(self):
        return {"candidates": [], "query_step": "Cancel addon", "query_error": "14047"}

    def test_slow_mcp_returns_local_results_without_waiting_for_background_work(self):
        pending = Future()
        pending.set_running_or_notify_cancel()
        with patch.object(plugins, "config_value", return_value="rovo"), \
                patch.object(storage, "settings", return_value={"rovo_retrieval_budget_seconds": .02}), \
                patch.object(plugins.HistoryIndex, "search", return_value=self.local_result()), \
                patch.object(retrieval_pool, "submit", return_value=pending):
            started = perf_counter()
            result = plugins.JiraPlugin().search_history("query", 5, .7)
            elapsed = perf_counter() - started
        pending.set_result([])
        self.assertLess(elapsed, .25)
        self.assertEqual(result["backend"], "local")
        self.assertEqual(result["retrieval_failures"]["rovo"], "TimeoutError")

    def test_slow_evidence_fetch_uses_the_same_remote_deadline(self):
        search, pending = Future(), Future()
        search.set_result(["DEMO-1"])
        pending.set_running_or_notify_cancel()
        with patch.object(plugins, "config_value", return_value="rovo"), \
                patch.object(storage, "settings", return_value={"rovo_retrieval_budget_seconds": .02}), \
                patch.object(plugins.HistoryIndex, "search", return_value=self.local_result()), \
                patch.object(retrieval_pool, "submit", side_effect=[search, pending]):
            result = plugins.JiraPlugin().search_history("query", 5, .7)
        pending.set_result(None)
        self.assertIn("TimeoutError", result["retrieval_failures"]["rovo_fetch"])
        self.assertEqual(result["candidates"], [])


class EvaluationTests(unittest.TestCase):
    def test_reports_recall_hit_rate_and_reciprocal_rank(self):
        cases = [{"id": "one", "query_text": "a", "verified": True,
                  "issue_key": "DEMO-current", "expected_source_keys": ["DEMO-1", "DEMO-2"]},
                 {"id": "two", "query_text": "b", "verified": True, "expected_source_keys": ["DEMO-3"]}]
        def search(text, top_k, min_score, excluded):
            if text == "a":
                self.assertIn("DEMO-current", excluded)
                return {"candidates": [{"key": "DEMO-other"}, {"key": "DEMO-1"}]}
            return {"candidates": []}
        result = evaluate(cases, search, 5)
        self.assertEqual(result["hit_rate_at_k"], .5)
        self.assertEqual(result["recall_at_k"], .25)
        self.assertEqual(result["mrr_at_k"], .25)
        self.assertNotIn("query_text", str(result))

    def test_unverified_or_self_matching_cases_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            for verified, key in ((False, "DEMO-1"), (True, "DEMO-current")):
                path.write_text(json.dumps({"id": "one", "query_text": "a", "verified": verified,
                                            "issue_key": "DEMO-current", "expected_source_keys": [key]}))
                with self.assertRaises(ValueError):
                    load_cases(path)

    def test_remote_slots_are_released_only_when_background_work_finishes(self):
        pending = Future()
        pending.set_running_or_notify_cancel()
        with patch.object(retrieval_pool, "_slots", BoundedSemaphore(1)), \
                patch.object(retrieval_pool._pool, "submit", return_value=pending):
            retrieval_pool.submit(lambda: None)
            with self.assertRaises(retrieval_pool.RetrievalBusy):
                retrieval_pool.submit(lambda: None)
            pending.set_result(None)
            self.assertTrue(retrieval_pool._slots.acquire(blocking=False))


if __name__ == "__main__":
    unittest.main()
