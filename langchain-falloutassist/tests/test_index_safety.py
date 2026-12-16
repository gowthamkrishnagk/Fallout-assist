"""Storage consistency under failures and ownership races.

Uses an in-memory stand-in for the Chroma store (same calls the index makes) and an
isolated SQLite database. Ownership races use real lease expiry and real threads.
"""
import copy
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from falloutassist_next import history, leases, plugins, storage
from falloutassist_next.config import DEFAULTS

try:  # discovered with -s tests, or run as tests.<module>
    import test_targeted_refresh as fixtures
except ImportError:
    from tests import test_targeted_refresh as fixtures


class Window:
    limit = 512

    def failure_text(self, item, budget=None):
        return f"Error: {item.get('error', '')}\nFailed Step: {item.get('step', '')}"

    def passages(self, text, prefix=""):
        # Long resolutions produce several passages, so one source spans several batches.
        return [f"{prefix}\nReference: {text[i:i + 40]}" for i in range(0, len(text), 40)]


class FakeEmbeddings:
    def __init__(self, store):
        self.store = store

    def embed_documents(self, texts):
        self.store.hook("embed")
        return [[float(len(text))] for text in texts]


class FakeCollection:
    def __init__(self, store):
        self.store = store

    def upsert(self, ids, embeddings, metadatas, documents):
        self.store.hook("write")
        for identifier, metadata, document in zip(ids, metadatas, documents):
            self.store.rows[identifier] = (dict(metadata), document)


class FakeStore:
    """The subset of langchain_chroma.Chroma used by HistoryIndex."""

    def __init__(self):
        self.rows: dict[str, tuple[dict, str]] = {}
        self.embeddings = FakeEmbeddings(self)
        self._collection = FakeCollection(self)
        self.fail_on: dict[str, int] = {}  # event -> remaining calls before it raises
        self.calls: dict[str, int] = {}

    def hook(self, event):
        self.calls[event] = self.calls.get(event, 0) + 1
        if event in self.fail_on:
            if self.fail_on[event] <= 0:
                raise RuntimeError(f"injected {event} failure")
            self.fail_on[event] -= 1

    def _match(self, metadata, where):
        if not where:
            return True
        if "$and" in where:
            return all(self._match(metadata, clause) for clause in where["$and"])
        (name, condition), = where.items()
        if isinstance(condition, dict) and "$in" in condition:
            return metadata.get(name) in condition["$in"]
        return metadata.get(name) == condition

    def get(self, where=None, include=None, ids=None):
        selected = [(i, m) for i, (m, _) in self.rows.items()
                    if (ids is None or i in ids) and self._match(m, where)]
        return {"ids": [i for i, _ in selected], "metadatas": [m for _, m in selected],
                "documents": [self.rows[i][1] for i, _ in selected]}

    def delete(self, ids=None, where=None):
        self.hook("delete")
        for identifier in list(self.rows):
            if (ids is not None and identifier in ids) or (ids is None and self._match(self.rows[identifier][0], where)):
                del self.rows[identifier]

    def similarity_search_with_score(self, query, k=4, filter=None):
        hits = [(Document(page_content=d, metadata=m), 0.0) for m, d in self.rows.values() if self._match(m, filter)]
        return hits[:k]

    def keys_with_text(self, marker):
        return {m["source_key"] for m, d in self.rows.values() if marker in d}


def item(key, body):
    return {"source_key": key, "source_type": "ticket", "step": "Cancel addon", "error": "14047 | Invalid plan",
            "summary": "Case", "body": body, "metadata": {}}


class Isolated(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        connect = storage.connect
        self.store = FakeStore()
        for target in (patch.object(storage, "database_backend", return_value="sqlite"),
                       patch.object(storage, "connect", side_effect=lambda: connect(Path(temporary.name) / "s.sqlite3")),
                       patch.object(history, "_store", return_value=self.store),
                       patch.object(history, "_embedding_window", return_value=Window())):
            target.start()
            self.addCleanup(target.stop)
        storage.initialize()
        self.index = history.HistoryIndex()

    def searchable(self, key):
        """Texts the search path would accept for this source right now."""
        hits = self.store.similarity_search_with_score("q", k=10_000, filter={"source_key": key})
        return [doc.page_content for doc, _ in self.index.active_hits(hits)] if hasattr(self.index, "active_hits") \
            else [doc.page_content for doc, _ in hits]


class ReopenIndexTests(unittest.TestCase):
    """The history refresh runs in its own process and writes to the index others have open."""

    def test_search_reopens_the_index_after_another_process_changed_it(self):
        from chromadb.errors import InternalError
        broken, fresh, reopened = Mock(), Mock(), []
        broken.similarity_search_with_score.side_effect = InternalError("Error finding id")
        fresh.similarity_search_with_score.return_value = []
        with patch.object(history, "_store", side_effect=lambda: fresh if reopened else broken), \
                patch.object(history, "_reopen_store", side_effect=lambda: reopened.append(1)), \
                patch.object(history, "_embedding_window", return_value=Window()), \
                patch.object(storage, "usable_document_count", return_value=1), \
                patch.object(storage, "settings", return_value=dict(DEFAULTS)), \
                patch.object(storage, "get_state", return_value=history.EMBEDDING_INDEX_VERSION), \
                patch.object(storage, "active_generations", return_value={}), \
                patch.object(storage, "graph_neighbors", return_value=[]), \
                patch.object(storage, "lexical_keys", return_value=[]):
            history.HistoryIndex().search("Failed Step: Activate\nError: E1", 5, 0.0, set())
        self.assertEqual(reopened, [1])
        self.assertTrue(fresh.similarity_search_with_score.called)


class RealChromaTests(unittest.TestCase):
    """The same replacement sequence against a real (temporary) Chroma collection."""

    def setUp(self):
        from langchain_chroma import Chroma
        from langchain_core.embeddings import DeterministicFakeEmbedding
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        connect = storage.connect
        self.store = Chroma(collection_name="replacement_test", embedding_function=DeterministicFakeEmbedding(size=16),
                            persist_directory=str(Path(temporary.name) / "v"))
        for target in (patch.object(storage, "database_backend", return_value="sqlite"),
                       patch.object(storage, "connect", side_effect=lambda: connect(Path(temporary.name) / "s.sqlite3")),
                       patch.object(history, "_store", return_value=self.store),
                       patch.object(history, "_embedding_window", return_value=Window())):
            target.start()
            self.addCleanup(target.stop)
        storage.initialize()
        self.index = history.HistoryIndex()

    def active_texts(self, key):
        hits = self.store.similarity_search_with_score("Reference", k=200, filter={"source_key": key})
        return [doc.page_content for doc, _ in self.index.active_hits(hits)]

    def test_replace_fail_recover_and_remove(self):
        self.store.add_texts(["legacy vector"], metadatas=[{"source_key": "SAC-1", "vector_leg": "failure"}],
                             ids=["SAC-1"])
        self.assertEqual(self.active_texts("SAC-1"), ["legacy vector"])
        self.index.upsert_many([item("SAC-1", "FIRST " * 20)])
        self.assertTrue(all("legacy" not in text for text in self.active_texts("SAC-1")))
        first = self.active_texts("SAC-1")
        with patch.object(storage, "activate_vector_generation", side_effect=RuntimeError("locked")),                 self.assertRaises(RuntimeError):
            self.index.upsert_many([item("SAC-1", "SECOND " * 20)])
        self.assertEqual(sorted(self.active_texts("SAC-1")), sorted(first))
        self.index.upsert_many([item("SAC-1", "THIRD " * 20)])
        texts = self.active_texts("SAC-1")
        self.assertTrue(texts and all("FIRST" not in t and "SECOND" not in t for t in texts))
        generations = {m.get("generation") for m in self.store.get(where={"source_key": "SAC-1"})["metadatas"]}
        self.assertEqual(len(generations), 2)  # active + the young never-activated attempt
        self.index.delete_many(["SAC-1"])
        self.assertEqual(self.active_texts("SAC-1"), [])


class MigrationScopeTests(Isolated):
    """Records indexed before vector_hash existed are re-embedded only if their text changed."""

    def legacy(self, key, body):
        # Vectors written by the previous code: same text, no generation, no vector_hash.
        index_item = item(key, body)
        for identifier, document in self.index._documents(index_item, "x", Window()):
            metadata = {k: v for k, v in document.metadata.items() if k != "generation"}
            self.store.rows[identifier.replace("::x", "")] = (metadata, document.page_content)
        storage.upsert_document({**index_item, "url": "u", "content_hash": "old", "issue_updated": "1"}, "high", [])

    def test_unchanged_legacy_text_is_not_re_embedded_but_changed_text_is(self):
        self.legacy("SAC-1", "Update the plan identifier and retry the failed step")
        prior = storage.source_document("SAC-1")
        same = {**item("SAC-1", "Update the plan identifier and retry the failed step"),
                "metadata": {"vector_hash": "new"}}
        changed = {**item("SAC-1", "Cancel the incorrect order"), "metadata": {"vector_hash": "new"}}
        self.assertTrue(plugins._vectors_current(prior, same))
        self.assertFalse(plugins._vectors_current(prior, changed))


class VectorReplacementTests(Isolated):
    """Blocker 2: replacing a source's vectors must never lose the working set."""
    OLD, NEW = "OLD-FIX " * 30, "NEW-FIX " * 30

    def seed(self):
        self.index.upsert_many([item("SAC-1", self.OLD)])
        self.assertTrue(any("OLD-FIX" in text for text in self.searchable("SAC-1")))

    def assert_old_still_searchable(self):
        texts = self.searchable("SAC-1")
        self.assertTrue(any("OLD-FIX" in text for text in texts), "previous vectors disappeared")
        self.assertFalse(any("NEW-FIX" in text for text in texts), "partial replacement became visible")

    def test_embedding_failure_keeps_old_vectors(self):
        self.seed()
        self.store.fail_on = {"embed": 0}
        with self.assertRaises(RuntimeError):
            self.index.upsert_many([item("SAC-1", self.NEW)])
        self.assert_old_still_searchable()

    def test_first_vector_write_failure_keeps_old_vectors(self):
        self.seed()
        self.store.fail_on = {"write": 0}
        with self.assertRaises(RuntimeError):
            self.index.upsert_many([item("SAC-1", self.NEW)])
        self.assert_old_still_searchable()

    def test_failure_in_the_middle_of_a_multi_batch_replacement_keeps_old_vectors(self):
        self.seed()
        self.store.fail_on = {"write": 1}  # first batch written, second fails
        with self.assertRaises(RuntimeError):
            self.index.upsert_many([item("SAC-1", "NEW-FIX " * 1200)])
        self.assert_old_still_searchable()

    def test_activation_failure_keeps_old_vectors(self):
        self.seed()
        with patch.object(storage, "activate_vector_generation", side_effect=RuntimeError("database locked")), \
                self.assertRaises(RuntimeError):
            self.index.upsert_many([item("SAC-1", self.NEW)])
        self.assert_old_still_searchable()

    def test_cleanup_failure_after_activation_shows_only_the_new_generation(self):
        self.seed()
        self.store.fail_on = {"delete": 0}
        with self.assertRaises(RuntimeError):
            self.index.upsert_many([item("SAC-1", self.NEW)])
        texts = self.searchable("SAC-1")
        self.assertTrue(any("NEW-FIX" in text for text in texts))
        self.assertFalse(any("OLD-FIX" in text for text in texts))
        # The leftover old generation is removed by the next successful replacement.
        self.store.fail_on = {}
        self.index.upsert_many([item("SAC-1", self.NEW)])
        self.assertFalse(self.store.keys_with_text("OLD-FIX"))

    def test_process_interruption_mid_replacement_keeps_old_vectors(self):
        self.seed()
        self.store.fail_on = {"write": 1}
        original = self.store.hook
        def interrupt(event):
            try:
                original(event)
            except RuntimeError:
                raise SystemExit(143)  # SIGTERM arrives during the second batch
        with patch.object(self.store, "hook", side_effect=interrupt), self.assertRaises(SystemExit):
            self.index.upsert_many([item("SAC-1", "NEW-FIX " * 1200)])
        self.assert_old_still_searchable()

    def test_removal_deactivates_before_deleting(self):
        self.seed()
        self.index.delete_many(["SAC-1"])
        self.assertEqual(self.searchable("SAC-1"), [])
        self.assertFalse(self.store.keys_with_text("OLD-FIX"))

    def test_memory_stays_bounded_to_batches(self):
        sizes = []
        original = history._write_batch
        def record(store, documents, identifiers, guard):
            sizes.append(len(documents))
            return original(store, documents, identifiers, guard)
        with patch.object(history, "_write_batch", side_effect=record):
            self.index.upsert_many([item(f"SAC-{n}", "FIX " * 900) for n in range(3)])
        self.assertTrue(sizes and max(sizes) <= 64)

    def test_successful_replacement_activates_new_and_removes_old(self):
        self.seed()
        self.index.upsert_many([item("SAC-1", self.NEW)])
        texts = self.searchable("SAC-1")
        self.assertTrue(texts and all("OLD-FIX" not in text for text in texts))
        self.assertFalse(self.store.keys_with_text("OLD-FIX"))


class TargetedRecoveryTests(Isolated):
    """Blocker 1: rerunning the same targeted refresh must finish pending vector work."""

    def setUp(self):
        super().setUp()
        patch.object(plugins.JiraPlugin, "base_url", return_value="https://jira.invalid").start()
        self.addCleanup(patch.stopall)
        self.plugin = plugins.JiraPlugin()

    def refresh(self, keys, returned, **kwargs):
        with patch.object(self.plugin, "_iter_search", return_value=iter(copy.deepcopy(returned))):
            return self.plugin.refresh_issues(keys, **kwargs)

    def test_same_targeted_refresh_recovers_after_an_embedding_failure(self):
        self.store.fail_on = {"embed": 0}
        with self.assertRaises(RuntimeError):
            self.refresh(["SAC-900001"], [fixtures.issue("SAC-900001")], dry_run=False)
        self.assertIn("SAC-900001", plugins._index_pending())
        self.store.fail_on = {}
        dry = self.refresh(["SAC-900001"], [fixtures.issue("SAC-900001")])
        self.assertEqual(dry["pending_vector_recovery"], ["SAC-900001"])
        report = self.refresh(["SAC-900001"], [fixtures.issue("SAC-900001")], dry_run=False)
        self.assertEqual(report["recovered"], ["SAC-900001"])
        self.assertNotIn("SAC-900001", plugins._index_pending())
        self.assertTrue(self.searchable("SAC-900001"))


    def test_repeated_failure_stays_recoverable_and_old_vectors_stay_searchable(self):
        self.refresh(["SAC-900001"], [fixtures.issue("SAC-900001")], dry_run=False)
        before = self.searchable("SAC-900001")
        changed = fixtures.issue("SAC-900001")
        changed["fields"]["comment"]["comments"][1]["body"] = (
            "|Cause|Replace active sim with wearable is incorrect order|\n"
            "|Solution applied|Cancelled the incorrect order and raised a new order for the wearable|")
        for _ in range(2):
            self.store.fail_on = {"write": 0}
            with self.assertRaises(RuntimeError):
                self.refresh(["SAC-900001"], [changed], dry_run=False)
            self.assertIn("SAC-900001", plugins._index_pending())
            self.assertEqual(self.searchable("SAC-900001"), before)
        self.store.fail_on = {}
        report = self.refresh(["SAC-900001"], [changed], dry_run=False)
        self.assertEqual((report["recovered"], report["still_pending"]), (["SAC-900001"], []))
        # Metadata and the active vectors now describe the same resolution.
        self.assertIn("raised a new order", storage.source_document("SAC-900001")["body"])
        passages = "".join(text.split("Reference: ", 1)[1] for text in self.searchable("SAC-900001")
                           if "Reference: " in text)
        self.assertIn("raised a new order", passages)
        self.assertEqual(len({m["generation"] for m, _ in self.store.rows.values()
                              if m["source_key"] == "SAC-900001"}), 1)

    def test_pending_work_outside_the_allowlist_is_untouched(self):
        plugins._mark_index_pending(["SAC-OTHER"])
        report = self.refresh(["SAC-900001"], [fixtures.issue("SAC-900001"), fixtures.issue("SAC-OTHER")],
                              dry_run=False)
        self.assertEqual(report["pending_vector_recovery"], [])
        self.assertIn("SAC-OTHER", plugins._index_pending())
        self.assertFalse(self.store.get(where={"source_key": "SAC-OTHER"})["ids"])

    def test_partial_batch_success_clears_only_completed_keys(self):
        self.store.fail_on = {"embed": 1}  # the first source embeds, the second fails
        with self.assertRaises(RuntimeError):
            self.refresh(["SAC-1", "SAC-2"], [fixtures.issue("SAC-1"), fixtures.issue("SAC-2")], dry_run=False)
        self.assertEqual(plugins._index_pending(), {"SAC-2"})
        self.assertTrue(self.searchable("SAC-1"))

    def test_pending_key_missing_from_jira_is_reported_and_kept(self):
        plugins._mark_index_pending(["SAC-404"])
        storage.upsert_document({**item("SAC-404", "existing fix"), "url": "u", "content_hash": "h",
                                 "issue_updated": "1"}, "high", [])
        report = self.refresh(["SAC-404"], [], dry_run=False)
        self.assertEqual((report["not_found"], report["still_pending"]), (["SAC-404"], ["SAC-404"]))
        self.assertIsNotNone(storage.source_document("SAC-404"))

    def test_dry_run_is_read_only(self):
        self.store.fail_on = {"embed": 0}
        with self.assertRaises(RuntimeError):
            self.refresh(["SAC-900001"], [fixtures.issue("SAC-900001")], dry_run=False)
        with storage.read_only(), patch.object(self.plugin, "_iter_search",
                                              return_value=iter([fixtures.issue("SAC-900001")])):
            report = self.plugin.refresh_issues(["SAC-900001"], dry_run=True)
            with self.assertRaises(Exception):
                storage.set_state("probe", "x")  # any write fails in this mode
        self.assertEqual(report["pending_vector_recovery"], ["SAC-900001"])


class StaleOwnerTests(Isolated):
    """Blocker 3: an owner whose lease lapsed must not write beside its replacement."""

    def test_stale_owner_cannot_write_after_takeover(self):
        old = leases.HeldLease("jira_ingest", ttl=1, renew_every=0.2, max_stall=0.3)
        self.assertTrue(old.acquire())
        time.sleep(1.6)  # The old run is stuck (no progress); its lease lapses.
        new = leases.HeldLease("jira_ingest")
        self.assertTrue(new.acquire())
        self.addCleanup(new.release)
        storage.upsert_document({**item("SAC-1", "replacement owner's fix"), "url": "u", "content_hash": "new",
                                 "issue_updated": "2"}, "high", [])
        # The old run wakes up and tries to continue through the normal ingestion path.
        with patch.object(plugins.JiraPlugin, "base_url", return_value="https://jira.invalid"), \
                patch.object(plugins.JiraPlugin, "_iter_search",
                             return_value=iter([fixtures.issue("SAC-1")])), \
                self.assertRaises(Exception), old.fenced():
            plugins.JiraPlugin().refresh_issues(["SAC-1"], dry_run=False, heartbeat=old.alive)
        self.assertEqual(storage.source_document("SAC-1")["body"], "replacement owner's fix")
        self.assertEqual(storage.lease_info("jira_ingest")["holder"], new.holder)

    def stale_and_replacement(self):
        """A run stalls (no progress, so no renewal), its lease expires, another run takes over."""
        old = leases.HeldLease("jira_ingest", ttl=1, renew_every=0.2, max_stall=0.3)
        self.assertTrue(old.acquire())
        time.sleep(1.6)
        new = leases.HeldLease("jira_ingest")
        self.assertTrue(new.acquire())
        self.addCleanup(new.release)
        return old, new

    def test_stale_owner_cannot_upsert_delete_update_or_release(self):
        first = leases.HeldLease("jira_ingest")
        self.assertTrue(first.acquire())
        with first.fenced():
            self.index.upsert_many([item("SAC-1", "ORIGINAL " * 20)])
        first.release()
        old, new = self.stale_and_replacement()
        with new.fenced():
            self.index.upsert_many([item("SAC-1", "REPLACEMENT " * 20)])
        with old.fenced():
            with self.assertRaises(storage.LeaseLost):
                self.index.upsert_many([item("SAC-1", "STALE " * 20)])
            with self.assertRaises(storage.LeaseLost):
                self.index.delete_many(["SAC-1"])
            with self.assertRaises(storage.LeaseLost):
                storage.upsert_document({**item("SAC-1", "stale"), "url": "u", "content_hash": "s",
                                         "issue_updated": "3"}, "high", [])
            with self.assertRaises(storage.LeaseLost):
                plugins._mark_index_pending(["SAC-1"])
        self.assertFalse(old.release())
        texts = self.searchable("SAC-1")
        self.assertTrue(any("REPLACEMENT" in text for text in texts))
        self.assertFalse(any("STALE" in text or "ORIGINAL" in text for text in texts))
        self.assertEqual(storage.lease_info("jira_ingest")["holder"], new.holder)

    def test_takeover_while_writer_is_between_its_check_and_its_write(self):
        """The old writer's own check passes (alive() is cached), then ownership moves."""
        old = leases.HeldLease("jira_ingest", ttl=1, renew_every=0.2, max_stall=0.3)
        self.assertTrue(old.acquire())
        time.sleep(1.6)
        self.assertTrue(old.alive(), "precondition: the cached check still says alive")
        new = leases.HeldLease("jira_ingest")
        self.assertTrue(new.acquire())
        self.addCleanup(new.release)
        with old.fenced(), self.assertRaises(storage.LeaseLost):
            storage.set_state("written_by", "old")
        self.assertEqual(storage.get_state("written_by"), "")

    def test_concurrent_writer_and_takeover_never_interleave(self):
        """A stalled writer keeps writing while another worker polls for the lease."""
        old = leases.HeldLease("jira_ingest", ttl=1, renew_every=0.2, max_stall=0.3)
        self.assertTrue(old.acquire())
        successes, stop = [], threading.Event()
        def writer():
            with old.fenced():
                while not stop.is_set():
                    try:
                        storage.set_state("writer", "old")
                        successes.append(time.monotonic())
                    except storage.LeaseLost:
                        pass
                    time.sleep(0.02)
        thread = threading.Thread(target=writer)
        thread.start()
        new = leases.HeldLease("jira_ingest")
        while not new.acquire():
            time.sleep(0.02)
        taken_over = time.monotonic()
        time.sleep(0.5)
        stop.set()
        thread.join()
        self.addCleanup(new.release)
        self.assertTrue(successes)
        self.assertTrue(all(moment < taken_over for moment in successes))

    def test_long_external_call_keeps_ownership_through_renewal(self):
        held = leases.HeldLease("jira_ingest", ttl=1, renew_every=0.2, max_stall=30)
        self.assertTrue(held.acquire())
        self.addCleanup(held.release)
        def slow(texts):
            time.sleep(1.8)  # longer than the lease; the renewal thread keeps it
            return [[1.0] for _ in texts]
        with patch.object(self.store.embeddings, "embed_documents", side_effect=slow), held.fenced():
            self.index.upsert_many([item("SAC-1", "SLOW-FIX " * 10)])
        self.assertTrue(any("SLOW-FIX" in text for text in self.searchable("SAC-1")))
        self.assertFalse(leases.HeldLease("jira_ingest").acquire())

    def test_renewal_database_failure_lets_the_lease_lapse_and_refuses_writes(self):
        held = leases.HeldLease("jira_ingest", ttl=1, renew_every=0.2, max_stall=30)
        with patch.object(storage, "renew_lease", side_effect=RuntimeError("database is locked")):
            self.assertTrue(held.acquire())
            time.sleep(1.6)
            replacement = leases.HeldLease("jira_ingest")
            self.assertTrue(replacement.acquire())
            self.addCleanup(replacement.release)
            with held.fenced(), self.assertRaises(storage.LeaseLost):
                storage.set_state("x", "stale")

    def test_expired_owner_cannot_reacquire_implicitly(self):
        held = leases.HeldLease("jira_ingest", ttl=1, renew_every=0.2, max_stall=0.3)
        self.assertTrue(held.acquire())
        time.sleep(1.6)
        self.assertFalse(storage.claim_lease("jira_ingest", held.holder, 300))
        self.assertFalse(storage.renew_lease("jira_ingest", held.holder, 300))


if __name__ == "__main__":
    unittest.main()
