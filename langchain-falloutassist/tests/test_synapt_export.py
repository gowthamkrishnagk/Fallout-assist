import json
import tempfile
import unittest
from pathlib import Path

from falloutassist_next import synapt_export as se

META = {
    "source": "ticket", "key": "SAC-900101", "url": "https://example.atlassian.net/browse/SAC-900101",
    "status": "Closed", "updated_ts": 1780844359.7, "is_assignee": "True",
    "step": "Cancel Addon WITH PRORATION in Aria",
    "error": "14047 | Invalid client plan instance identifier",
    "order_type": "Change", "order_reason": "Change Plan",
    "summary": "ORDER_FALLOUT: 17875550107 - Order: 09000001 (Order Id: 801Xx00000DEMO1AAA)",
    "assignee": "Some Person", "comment_author": "Some Person",
    "comment_body": ("=== FIX ===\nRoot Cause: stale ReliesOn item\n"
                     "# Open order 801Xx00000DEMO1AAA and the item for 17875550107.\n"
                     "# Change its Action field to Disconnect.\n"
                     "# Retry; see SAC-900102 if it repeats. Mail ops@example.com\n=== END ==="),
    "wa_system": "", "wa_customer": "", "wa_category": "", "wa_cause": "", "wa_solution": "",
}


class ScrubTests(unittest.TestCase):
    def test_placeholders(self):
        out = se.scrub("Order 801Xx00000DEMO1AAA msisdn 17875550107 mail a.b@x.com ip 10.1.2.3")
        self.assertEqual(out, "Order <SF_ID> msisdn <NUMBER> mail <EMAIL> ip <IP>")

    def test_keeps_ticket_keys_codes_and_words(self):
        text = "see SAC-900102, error 14047, step 3, ResourceId and FulfilmentRequestLine"
        self.assertEqual(se.scrub(text), text)

    def test_hyphenated_account_number_scrubbed(self):
        self.assertEqual(se.scrub("BAN CAN 123456-20000001"), "BAN CAN <NUMBER>-<NUMBER>")

    def test_sf_id_inside_soql_keeps_query_readable(self):
        soql = "WHERE OrderId__c = '801Xx00000DEMO2AAA'"
        self.assertEqual(se.scrub(soql), "WHERE OrderId__c = '<SF_ID>'")


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.doc = se.render(META)

    def test_signature_steps_and_cause(self):
        self.assertIn("- Failed Step: Cancel Addon WITH PRORATION in Aria", self.doc)
        self.assertIn("- Error: Invalid client plan instance identifier", self.doc)
        self.assertIn("- Error Code: 14047", self.doc)
        self.assertIn("## Cause\nstale ReliesOn item", self.doc)
        self.assertIn("2. Change its Action field to Disconnect.", self.doc)

    def test_no_identifiers_or_people(self):
        for leaked in ("801Xx00000DEMO1AAA", "17875550107", "09000001", "ops@example.com",
                       "Some Person"):
            self.assertNotIn(leaked, self.doc)

    def test_provenance_kept(self):
        self.assertIn("SAC-900101 (https://example.atlassian.net/browse/SAC-900101)", self.doc)
        self.assertIn("SAC-900102", self.doc)

    def test_pasted_table_uses_parsed_fields_not_raw_rows(self):
        meta = {**META, "comment_body": (
            "=== FIX ===\nRoot Cause: reserved MSISDN\n# Changed line status and retried\n"
            "|BAN CAN|123456-20000001| |MSISDN|17875550107| |Cause|reserved MSISDN| "
            "|Solution applied|Network deep clean up then retry|\n=== END ==="),
            "wa_solution": "Network deep clean up then retry"}
        doc = se.render(meta)
        self.assertNotIn("|BAN", doc)
        self.assertNotIn("20000001", doc)
        self.assertIn("1. Changed line status and retried", doc)
        self.assertIn("Network deep clean up then retry", doc)

    def test_ingest_args_never_expire(self):
        args = se.ingest_args(META, self.doc)
        self.assertEqual((args["document_type"], args["has_ttl"], args["filename"]),
                         ("sop", False, "SAC-900101.md"))

    def test_fixed_graph_schema_sent(self):
        args = se.ingest_args(META, self.doc)
        entities = json.loads(args["entity_types"])
        rels = json.loads(args["relationship_types"])
        self.assertIn("FailureSignature", entities)
        self.assertIn("WorkaroundStep", entities)
        self.assertIn("RESOLVED_BY", rels)
        self.assertEqual(args["extraction_mode"], "precise")

    def test_one_ticket_one_chunk_settings(self):
        args = se.ingest_args(META, self.doc)
        self.assertEqual((args["chunking_type"], args["chunk_size"], args["chunk_overlap"]),
                         ("fixed_size", 1024, 0))
        self.assertLessEqual(len(self.doc), se.CHUNK_CHAR_BUDGET)


class SelectionTests(unittest.TestCase):
    def test_best_comment_per_ticket_and_unusable_skipped(self):
        weak = {**META, "comment_body": "done", "comment_index": 1}
        empty = {**META, "key": "SAC-1", "comment_body": "fixed"}
        best = se.best_per_ticket([weak, META, empty])
        self.assertEqual({m["key"] for m in best}, {"SAC-900101", "SAC-1"})
        self.assertIn("=== FIX ===", next(m for m in best if m["key"] == "SAC-900101")["comment_body"])
        self.assertEqual(se.usable(empty), (False, "no actionable resolution"))

    def test_dry_run_is_incremental_and_never_pushes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            first = se.export([META], out)
            self.assertEqual((first["written"], first["pushed"]), (1, 0))
            manifest = json.loads((out / "manifest.json").read_text("utf-8"))
            self.assertFalse(manifest["SAC-900101"]["pushed"])
            self.assertTrue((out / "docs" / "SAC-900101.md").exists())


BOT_BODY = ("h3. 🔴 A required system was unavailable {color:#DE350B}*No fix is suggested. "
            "Human review required.*{color} [Copy resolution format|http://10.0.0.1:8012/"
            "resolution/eyJpc3N1ZSI6IlNBQyJ9.sig]")


class BotCommentTests(unittest.TestCase):
    def test_bot_only_ticket_is_skipped(self):
        bot = {**META, "comment_body": BOT_BODY}
        self.assertEqual(se.usable(bot)[0], False)
        self.assertIn("bot", se.usable(bot)[1])

    def test_human_comment_beats_longer_bot_comment(self):
        bot = {**META, "comment_body": BOT_BODY * 3, "comment_index": 1}
        best = se.best_per_ticket([bot, META])
        self.assertFalse(se.is_bot_comment(best[0]["comment_body"]))


class BudgetTests(unittest.TestCase):
    def test_long_ticket_fits_one_chunk_and_keeps_steps(self):
        meta = {**META,
                "error": "Provisioning rolled back due to error " + "X" * 220,
                "comment_body": ("=== FIX ===\nRoot Cause: " + "because " * 60 + "\n"
                                 "# Change the line status to reserved.\n"
                                 "# Ask Nokia for a network deep clean-up.\n"
                                 "# Retry the failed step.\n"
                                 + "extra context " * 40 + "\n=== END ==="),
                "wa_system": "Salesforce", "wa_category": "Nokia issue"}
        doc = se.render(meta)
        self.assertLessEqual(len(doc), se.CONTENT_BUDGET)
        for must in ("## Failure signature", "- Error: Provisioning rolled back",
                     "1. Change the line status to reserved.",
                     "2. Ask Nokia for a network deep clean-up.", "3. Retry the failed step.",
                     "SAC-900101"):
            self.assertIn(must, doc)


class BackoffTests(unittest.TestCase):
    def test_waits_out_rate_limit_then_succeeds(self):
        waits, attempts = [], []

        class Limited:
            def call(self, name, args, allow_write=False):
                attempts.append(1)
                if len(attempts) < 3:
                    raise RuntimeError("Ingestion service returned 429: Ingestion limit "
                                       "reached for this agent. Retry after 60 seconds.")
                return {"job_id": "j1"}

        out = se._ingest_with_backoff(Limited(), {"filename": "x.md"}, sleep=waits.append)
        self.assertEqual(out, {"job_id": "j1"})
        self.assertEqual(waits, [62, 62])

    def test_other_errors_are_not_retried(self):
        class Broken:
            def call(self, name, args, allow_write=False):
                raise RuntimeError("HTTP 500")
        with self.assertRaises(RuntimeError):
            se._ingest_with_backoff(Broken(), {}, sleep=lambda s: None)


class PushTests(unittest.TestCase):
    def test_stops_at_first_access_error(self):
        calls = []

        class Denied:
            def call(self, name, args, allow_write=False):
                calls.append(args["filename"])
                raise RuntimeError("client 'x' has no access to 'trident_ingest' on 'p'")

        other = {**META, "key": "SAC-2"}
        import falloutassist_next.synapt as synapt_mod
        original = synapt_mod.SynaptClient
        synapt_mod.SynaptClient = Denied
        try:
            with tempfile.TemporaryDirectory() as tmp:
                report = se.export([META, other], Path(tmp), push=True)
        finally:
            synapt_mod.SynaptClient = original
        self.assertEqual(len(calls), 1)
        self.assertEqual(report["pushed"], 0)
        self.assertIn("stopped: the Synapt client lacks ingest access", report["errors"])


if __name__ == "__main__":
    unittest.main()
