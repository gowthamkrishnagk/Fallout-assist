"""Cleaning, review hold and the per-document ingest trace of the knowledge writer."""
import json
import unittest
from unittest.mock import Mock, patch

import test_knowledge_writer as base
from falloutassist_next import ingest_trace as trace
from falloutassist_next import knowledge_writer as kw
from falloutassist_next import storage, synapt_clean, synapt_export, ticket_index

PEOPLE = synapt_clean.People({"Asha Engineer", "Maria Lopez", "Mark Retry", "SAC BOT"})


def clean(body, **meta):
    out, found = synapt_clean.clean({"comment_body": body, **meta}, PEOPLE)
    return out["comment_body"], found, synapt_clean.doubts(out, PEOPLE)


class CleanTests(unittest.TestCase):
    def test_phone_formats_are_removed_and_fix_text_is_not(self):
        for phone in ("787-555-1234", "(787) 555-1234", "787.555.1234", "787 555 1234", "+1 787-555-1234"):
            self.assertEqual(clean(f"Call {phone} then retry")[0], "Call <PHONE> then retry", phone)
        for text in ("Error 14081 on step 3-4", "REST910-General error", "Updated 2026-12-15 10:20:30", "SAC-900108",
                     "Set 192.0.2.10 as host", "Mark the step complete and Retry it"):
            self.assertEqual(clean(text), (text, {}, []), text)

    def test_mentions_names_and_ids(self):
        text, found, doubts = clean("Hi [~accountid:712020:ab-cd], Maria Lopez fixed 3f2504e0-4f89-11d3-9a0c-0305e82c3301. Asha retried it",
                                    assignee="Asha Engineer")
        self.assertEqual(text, "Hi <PERSON>, <PERSON> fixed <ID>. <PERSON> retried it")
        self.assertEqual((found, doubts), ({"user mentions": 1, "ids": 1, "names": 2}, []))
        self.assertEqual(clean("Asked [~accountid:712020:trunc")[0], "Asked <PERSON>")

    def test_uncertain_names_are_held_and_the_text_is_kept(self):
        for body in ("Hi Carlos, retried the step", "Told Mrs. Rivera to wait", "Customer name: Juan Perez", "Maria retried it",
                     "@maria Rivera retried it"):
            self.assertTrue(clean(body)[2], body)
        for body in ("Hi Team, retried the step", "Thanks, Please retry", "Customer name: N/A", "@maria Please retry"):
            self.assertEqual(clean(body)[2], [], body)
        self.assertIn("Carlos", clean("Hi Carlos, retried the step")[0])
        self.assertNotIn("Carlos", " ".join(clean("Hi Carlos, retried the step")[2]))

    def test_failure_signature_keeps_the_values_the_verifier_compares(self):
        meta = {"comment_body": "x", "error": "Maria Lopez 3f2504e0-4f89-11d3-9a0c-0305e82c3301 call 787-555-1234"}
        self.assertEqual(synapt_clean.clean(meta, PEOPLE)[0]["error"],
                         "Maria Lopez 3f2504e0-4f89-11d3-9a0c-0305e82c3301 call <PHONE>")


class WriterTests(base.KnowledgeWriterTests):
    """Uses the writer's fixtures (load_tests runs only the cases defined here)."""
    DIRTY = base.FIX.replace("Retry the failed step.", "Call 787-555-1234 and retry the failed step.")
    DOUBT = base.FIX.replace("Retry the failed step.", "Hi Carlos, retry the failed step.")

    def offer(self, body, key="SAC-1", **kwargs):
        self.sync([base.raw_issue(key, body=body, **kwargs)])
        return kw.enqueue(kw._new_report(), since=self.past)

    def stages(self, key="SAC-1"):
        return [(e["stage"], e["status"]) for e in trace.events(key)]

    def test_cleaned_document_is_queued_with_a_trace_that_holds_no_text(self):
        report = self.offer(self.DIRTY)
        self.assertEqual((report["queued"], report["cleaned"]), (1, {"phone numbers": 1}))
        self.assertNotIn("555-1234", self.outbox()[0]["content"])
        self.assertEqual(self.stages(), [("detect", "ok"), ("build", "ok"), ("clean", "ok"), ("queue", "ok")])
        self.assertNotIn("ReliesOn", json.dumps(trace.events("SAC-1")))

    def test_held_document_is_never_sent_until_approved(self):
        report = self.offer(self.DOUBT)
        self.assertEqual((report["held"], report["queued"]), (1, 0))
        client = base.FakeClient()
        self.assertEqual(kw.send(client, 10, kw._new_report())["sent"], 0)
        [row] = kw.documents(status="held", with_content=True)
        self.assertIsNone(kw.documents(status="held")[0]["content"])
        with self.assertRaises(kw.ReviewConflict):
            kw.review(row["id"], "approve", "admin", "stale-hash")
        with self.assertRaises(ValueError):
            kw.review(row["id"], "approve", "admin", row["content_hash"], "A text without its source section, long enough to pass")
        fixed = row["content"].replace("Hi Carlos, retry", "Retry")
        kw.review(row["id"], "approve", "admin", row["content_hash"], fixed)
        report = kw.send(client, 10, kw._new_report())
        kw.confirm(client, report)
        self.assertNotIn("Carlos", client.calls[0][1]["content"])
        self.assertEqual(self.stages()[2:], [("clean", "held"), ("review", "ok"), ("queue", "ok"),
                                             ("trident_ingest", "ok"), ("trident_ingest_status", "ok")])
        self.assertEqual(kw.where_is("sac-1")["answer"], "Saved in Synapt. It has no expiry date.")

    def test_job_id_and_states_in_the_shape_synapt_really_answers(self):
        answer = {"accepted": True, "connector_type": "content", "response": [
            {"req_id": "r-1", "job_id": "job-9", "status": "queued", "filename": "SAC-1.md", "warnings": [], "client_ref": None}]}
        self.assertEqual(kw._job_id(answer), "job-9")
        self.assertEqual(kw._job_id({"accepted": True, "response": []}), "")
        for state, expected in (("processing", "accepted"), ("awaiting_review", "accepted"), ("completed", "indexed")):
            status = {"job_id": "job-9", "status": state, "stage": "eval", "error": None, "awaiting_review": False}
            client = base.FakeClient(ingest=lambda _: answer, status=lambda _: status)
            if state == "processing":
                self.offer(base.FIX)
                kw.send(client, 10, kw._new_report())
            kw.confirm(client, kw._new_report())
            self.assertEqual(self.outbox()[0]["status"], expected, state)
        self.assertIn("dead_lettered", kw._FAILED)

    def test_declined_document_stays_declined_until_the_ticket_changes(self):
        self.offer(self.DOUBT)
        [row] = kw.documents()
        kw.review(row["id"], "decline", "admin", row["content_hash"])
        later = "2026-12-13T10:00:00.000+0000"
        self.offer(self.DOUBT, updated="2026-12-12T10:00:00.000+0000")
        self.assertEqual(self.outbox()[0]["status"], "declined")
        self.offer(base.FIX, updated=later)
        self.assertEqual([(r["version"], r["status"]) for r in self.outbox()], [(1, "queued")])

    def test_documents_waiting_from_before_cleaning_are_cleaned_before_sending(self):
        self.sync([base.raw_issue("SAC-1", body=self.DIRTY), base.raw_issue("SAC-2", body=self.DOUBT)])
        kw.enqueue(kw._new_report(), since=self.past)
        raw = synapt_export.render(ticket_index.records_for_keys(["SAC-2"])[0])
        with storage.connect() as db:
            db.execute("UPDATE synapt_outbox SET clean_version=0, status='queued', content='uncleaned 787-555-1234', content_hash='old' "
                       "WHERE doc_key='SAC-1'")
            db.execute("UPDATE synapt_outbox SET clean_version=0, status='queued', content=?, content_hash=? WHERE doc_key='SAC-2'",
                       (raw, synapt_export.content_hash(raw)))
        self.assertEqual(kw.send(base.FakeClient(), 10, kw._new_report())["sent"], 0)
        report = kw._new_report()
        kw.reclean(report)
        self.assertEqual({r["doc_key"]: r["status"] for r in self.outbox()}, {"SAC-1": "queued", "SAC-2": "held"})
        self.assertNotIn("555-1234", self.outbox()[0]["content"])
        again = kw._new_report()
        kw.reclean(again)
        self.assertEqual(again["recleaned"], 0)

    def test_waiting_document_whose_ticket_left_the_index_is_held(self):
        self.offer(base.FIX)
        with storage.connect() as db:
            db.execute("UPDATE synapt_outbox SET clean_version=0")
            db.execute("DELETE FROM ticket_index_records")
        kw.reclean(kw._new_report())
        self.assertEqual(self.outbox()[0]["status"], "held")

    def test_text_the_old_sync_already_sent_is_reported_not_sent_again(self):
        self.sync([base.raw_issue("SAC-1", body=self.DIRTY)])
        meta = ticket_index.records_for_keys(["SAC-1"])[0]
        kw.import_manifest({"SAC-1": {"hash": synapt_export.content_hash(synapt_export.render(meta)), "pushed": True}})
        report = kw.enqueue(kw._new_report(), since=self.past)
        self.assertEqual((report["unchanged"], report["queued_versions"], report["sent_before_cleaning"]), (1, 0, ["SAC-1"]))

    def test_skips_and_errors_are_traced_once(self):
        self.offer("retried")
        with storage.connect() as db:
            db.execute("DELETE FROM app_state WHERE key=?", (kw.STATE_WATERMARK,))
        kw.enqueue(kw._new_report())
        self.assertEqual(self.stages(), [("build", "skipped")])
        self.assertEqual(kw.where_is("SAC-1")["answer"], "Not sent: no actionable resolution.")
        self.offer(base.FIX, key="SAC-2")

        def limited(_):
            raise RuntimeError("HTTP 429: Retry after 61 seconds")
        kw.send(base.FakeClient(ingest=limited), 10, kw._new_report())
        self.assertEqual(self.stages("SAC-2")[-1], ("trident_ingest", "waiting"))

    @patch.dict("os.environ", {"KNOWLEDGE_INGEST_JQL": "project = SAC"})
    def test_langfuse_copy_is_separate_and_retried(self):
        self.offer(self.DIRTY)
        down = Mock()
        down.create_trace_id.return_value = "a" * 32
        down.flush.side_effect = ConnectionError("down")
        with self.assertRaises(ConnectionError):
            trace.export_to_langfuse(down)
        up = Mock()
        up.create_trace_id.side_effect = lambda seed: seed
        self.assertEqual(trace.export_to_langfuse(up), 4)
        self.assertEqual(trace.export_to_langfuse(up), 0)
        self.assertEqual({c.kwargs["trace_context"]["trace_id"] for c in up.create_event.call_args_list},
                         {"synapt-ingest:SAC-1:v1"})
        storage.update_settings({"langfuse_enabled": True}, "tester")
        with patch.object(trace, "export_to_langfuse", side_effect=ConnectionError("down")):
            report = kw.run_once("dry_run", plugin=base.FakePlugin([base.raw_issue("SAC-1")]), full=False)
        self.assertEqual(report["trace_error"], "ConnectionError")
        self.assertIn("outbox", report)

    def test_review_api_is_admin_only_and_hides_held_text_from_viewers(self):
        from fastapi.testclient import TestClient
        from auth_helper import sign_in
        from falloutassist_next import web
        self.offer(self.DOUBT)
        admin, url = TestClient(web.app), "/api/ops/synapt-documents"
        self.assertEqual(admin.get(url).status_code, 401)
        admin.headers.update(sign_in(admin))
        [row] = admin.get(url, params={"status": "held"}).json()["documents"]
        self.assertIn("Carlos", row["content"])
        self.assertIn("Held for review", admin.get(url, params={"key": "SAC-1"}).json()["answer"])
        review = {"action": "decline", "content_hash": row["content_hash"]}
        web.app.dependency_overrides[web._viewer] = lambda: {"role": "viewer", "email": "v"}
        self.addCleanup(web.app.dependency_overrides.clear)
        self.assertIsNone(admin.get(url, params={"status": "held"}).json()["documents"][0]["content"])
        web.app.dependency_overrides.clear()
        with patch.object(web, "_signed_in", return_value={"role": "viewer", "email": "v"}):
            self.assertEqual(admin.post(f"{url}/{row['id']}/review", json=review).status_code, 403)
        self.assertEqual(admin.post(f"{url}/missing/review", json=review).status_code, 404)
        self.assertEqual(admin.post(f"{url}/{row['id']}/review", json=review).json()["status"], "declined")
        self.assertEqual(admin.post(f"{url}/{row['id']}/review", json=review).status_code, 409)

    def test_existing_outbox_gets_the_new_columns(self):
        with storage.connect() as db:
            for column in ("clean_version", "hold_reason", "reviewed_by"):
                db.execute(f"ALTER TABLE synapt_outbox DROP COLUMN {column}")
        storage.initialize()
        self.assertEqual(self.offer(base.FIX)["queued"], 1)


def load_tests(loader, _tests, _pattern):
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(CleanTests))
    suite.addTests(WriterTests(name) for name in WriterTests.__dict__ if name.startswith("test_"))
    return suite


if __name__ == "__main__":
    unittest.main()
