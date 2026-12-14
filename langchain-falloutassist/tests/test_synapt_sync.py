import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from falloutassist_next import synapt, synapt_sync

BODY = ("=== FIX ===\nRoot Cause: stale ReliesOn item\n# Open the ReliesOn item.\n"
        "# Change its Action field to Disconnect.\n# Retry the failed step.\n=== END ===")


def ticket(key, updated_ts, body=BODY, step="Cancel Addon WITH PRORATION in Aria"):
    return {"source": "ticket", "key": key, "url": f"https://example.atlassian.net/browse/{key}",
            "status": "Closed", "updated_ts": float(updated_ts), "is_assignee": "True",
            "step": step, "error": "ReliesOn item should be disconnected",
            "order_type": "Change", "order_reason": "Change Plan", "comment_body": body,
            "summary": "ORDER_FALLOUT: 17875550107", "assignee": "Someone"}


def make_index(path: Path, metas: list[dict]) -> None:
    """Minimal Chroma 0.5 layout: each ticket chunk in both ticket collections."""
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE collections (id TEXT, name TEXT);
        CREATE TABLE segments (id TEXT, scope TEXT, collection TEXT);
        CREATE TABLE embeddings (id INTEGER PRIMARY KEY, segment_id TEXT, embedding_id TEXT,
                                 seq_id BLOB, created_at TEXT);
        CREATE TABLE embedding_metadata (id INTEGER, key TEXT, string_value TEXT,
                                         int_value INTEGER, float_value REAL, bool_value INTEGER);
        INSERT INTO collections VALUES ('c1','workarounds_step'),('c2','workarounds_error'),
                                       ('c3','workarounds_docs_step');
        INSERT INTO segments VALUES ('s1v','VECTOR','c1'),('s1','METADATA','c1'),
                                    ('s2','METADATA','c2'),('s3','METADATA','c3');
    """)
    for meta in metas:
        for segment in ("s1", "s2"):
            cur = db.execute("INSERT INTO embeddings (segment_id, embedding_id) VALUES (?, ?)",
                             (segment, f"{meta['key']}_c0"))
            rowid = cur.lastrowid
            db.execute("INSERT INTO embedding_metadata (id, key, string_value) VALUES (?, 'chroma:document', 'x')",
                       (rowid,))
            for k, v in meta.items():
                col = "float_value" if isinstance(v, float) else "string_value"
                db.execute(f"INSERT INTO embedding_metadata (id, key, {col}) VALUES (?, ?, ?)", (rowid, k, v))
    db.commit()
    db.close()


class FakeClient:
    calls: list = []

    def call(self, name, args, allow_write=False):
        FakeClient.calls.append(args["filename"])
        return {"accepted": True, "response": [{"job_id": "j-" + args["filename"]}]}


class SyncTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.index = self.dir / "chroma.sqlite3"
        self.state = self.dir / "state"
        FakeClient.calls = []
        p = patch.object(synapt, "SynaptClient", FakeClient)
        p.start()
        self.addCleanup(p.stop)

    def test_reads_only_tickets_updated_since_cutoff_and_dedups_collections(self):
        make_index(self.index, [ticket("SAC-1", 100), ticket("SAC-2", 300)])
        rows = synapt_sync.read_records(self.index, 200)
        self.assertEqual([r["key"] for r in rows], ["SAC-2"])
        self.assertNotIn("chroma:document", rows[0])
        self.assertEqual(rows[0]["comment_body"], BODY)

    def test_index_is_opened_read_only(self):
        make_index(self.index, [ticket("SAC-1", 100)])
        before = self.index.read_bytes()
        synapt_sync.read_records(self.index, 0)
        self.assertEqual(self.index.read_bytes(), before)

    def test_first_run_fixes_cutoff_at_now_so_history_is_never_pushed(self):
        make_index(self.index, [ticket("SAC-1", 100), ticket("SAC-2", 300)])
        report = synapt_sync.run(self.index, self.state, push=True, now=1000)
        self.assertEqual((report["records_read"], report["pushed"]), (0, 0))
        self.assertEqual(FakeClient.calls, [])
        state = json.loads((self.state / "sync_state.json").read_text("utf-8"))
        self.assertEqual(state["since"], 1000)

    def test_new_ticket_after_cutoff_is_pushed_once(self):
        make_index(self.index, [ticket("SAC-1", 100)])
        synapt_sync.run(self.index, self.state, push=True, now=1000)     # sets cut-off
        self.index.unlink()
        make_index(self.index, [ticket("SAC-1", 100), ticket("SAC-3", 1500)])  # SAC-3 resolved later
        first = synapt_sync.run(self.index, self.state, push=True, now=2000)
        second = synapt_sync.run(self.index, self.state, push=True, now=3000)
        self.assertEqual(first["pushed"], 1)
        self.assertEqual(FakeClient.calls, ["SAC-3.md"])
        self.assertEqual((second["pushed"], second["unchanged"]), (0, 1))

    def test_edited_ticket_already_in_synapt_is_counted_not_resent(self):
        make_index(self.index, [ticket("SAC-3", 1500)])
        synapt_sync.run(self.index, self.state, push=True, since="1970-01-01T00:00:00")
        edited = BODY.replace("Retry the failed step.", "Retry the failed step twice.")
        self.index.unlink()
        make_index(self.index, [ticket("SAC-3", 1600, body=edited)])
        report = synapt_sync.run(self.index, self.state, push=True, now=2000)
        self.assertEqual(report["changed_not_sent"], ["SAC-3"])
        self.assertEqual(FakeClient.calls, ["SAC-3.md"])                 # only the first send

    def test_dry_run_sends_nothing_and_push_later_still_sends(self):
        make_index(self.index, [ticket("SAC-4", 1500)])
        dry = synapt_sync.run(self.index, self.state, since="1970-01-01T00:00:00")
        self.assertEqual((dry["mode"], dry["written"], dry["pushed"]), ("dry_run", 1, 0))
        self.assertEqual(FakeClient.calls, [])
        real = synapt_sync.run(self.index, self.state, push=True)
        self.assertEqual(real["pushed"], 1)

    def test_bot_comment_ticket_is_skipped(self):
        bot = "h3. No fix is suggested. Human review required. [Copy resolution format|http://x:8012/resolution/eyJ]"
        make_index(self.index, [ticket("SAC-5", 1500, body=bot)])
        report = synapt_sync.run(self.index, self.state, push=True, since="1970-01-01T00:00:00")
        self.assertEqual(report["pushed"], 0)
        self.assertEqual(FakeClient.calls, [])


if __name__ == "__main__":
    unittest.main()
