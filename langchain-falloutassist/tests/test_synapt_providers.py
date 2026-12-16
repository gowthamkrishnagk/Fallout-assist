"""Two Synapt providers: tickets that expire, SOPs that never do."""
import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import test_knowledge_writer as base
from falloutassist_next import ingest_trace as trace
from falloutassist_next import knowledge_writer as kw
from falloutassist_next import chat, storage, synapt, ticket_index

SOP_ID, OTHER_ID = "a" * 32, "b" * 32
STEP, ERROR = "Insurance Details to Asurion", "14081 | Plan instance already cancelled"


class Client(base.FakeClient):
    def __init__(self, provider_id, **kwargs):
        super().__init__(**kwargs)
        self.provider_id = provider_id

    @property
    def sent(self):
        return [arguments for name, arguments, _ in self.calls if name == "trident_ingest"]


def jira_time(days_ago):
    return (datetime.now(timezone.utc) - timedelta(days=days_ago, hours=1)).strftime("%Y-%m-%dT%H:%M:%S.000+0000")


def resolved_issue(key, resolved_days_ago, updated_days_ago=0):
    raw = base.raw_issue(key, updated=jira_time(updated_days_ago))
    raw["fields"]["comment"]["comments"][0]["created"] = jira_time(resolved_days_ago)
    raw["changelog"] = {"histories": [{"created": jira_time(resolved_days_ago), "author": base.ENGINEER,
                                       "items": [{"field": "status", "toString": "Resolved"}]}]}
    return raw


class ProviderTests(unittest.TestCase):
    setUp = base.KnowledgeWriterTests.setUp
    sync = base.KnowledgeWriterTests.sync
    outbox = base.KnowledgeWriterTests.outbox

    def configure(self, tickets="", sops="", ttl=0):
        storage.update_connection_config({"SYNAPT_TICKET_PROVIDER_ID": tickets, "SYNAPT_SOP_PROVIDER_ID": sops}, "t")
        storage.update_settings({"synapt_ticket_ttl_days": ttl}, "t")

    def add_sop(self, document_id=SOP_ID, text="Open the account.\nRetry the failed step.", status="ready", error=ERROR):
        with storage.connect() as db:
            db.execute("INSERT INTO uploaded_documents (id,title,kind,filename,media_type,file_base64,text_content,"
                       "context_json,byte_size,status,uploaded_by,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                       (document_id, "Asurion insurance SOP", "sop", "a.docx", "x", "", text,
                        json.dumps({"step": STEP, "error": error}), 1, status, "t", storage.utc_now()))

    def run_writer(self, issues, tickets=None, sops=None, mode="push"):
        with patch.dict("os.environ", {"KNOWLEDGE_INGEST_JQL": "project = SAC"}):
            return kw.run_once(mode, since=1.0, client=tickets, sop_client=sops, plugin=base.FakePlugin(issues))

    # ── expiry ──────────────────────────────────────────────────────────────
    def test_ticket_expiry_counts_from_the_resolved_date_not_the_last_update(self):
        self.configure("tickets-1", ttl=90)
        tickets = Client("tickets-1")
        self.run_writer([resolved_issue("SAC-1", 14, updated_days_ago=0), resolved_issue("SAC-2", 95, updated_days_ago=1)],
                        tickets)
        [sent] = tickets.sent
        self.assertEqual((sent["filename"], sent["has_ttl"], sent["ttl_days"]), ("SAC-1.md", True, 76))
        [row] = self.outbox()
        self.assertEqual(row["provider_id"], "tickets-1")
        days = (datetime.fromisoformat(row["expires_at"]) - datetime.now(timezone.utc)).days
        self.assertIn(days, (75, 76))
        self.assertIn("It should expire on", kw.where_is("SAC-1")["answer"])
        self.assertEqual(kw.where_is("SAC-2")["answer"], "Not sent: resolved 90 or more days ago.")

    def test_expiry_off_says_so_on_every_send(self):
        self.configure("tickets-1")
        tickets = Client("tickets-1")
        self.run_writer([resolved_issue("SAC-1", 400)], tickets)
        self.assertIs(tickets.sent[0]["has_ttl"], False)
        self.assertNotIn("ttl_days", tickets.sent[0])

    def test_ticket_that_ran_out_while_waiting_is_not_sent(self):
        self.configure("tickets-1", ttl=90)
        self.run_writer([resolved_issue("SAC-1", 10)], mode="dry_run")
        with storage.connect() as db:
            db.execute("UPDATE synapt_outbox SET resolved_at=?", ((datetime.now(timezone.utc) - timedelta(days=91)).isoformat(),))
        tickets = Client("tickets-1")
        report = kw.send(tickets, 10, kw._new_report())
        self.assertEqual((tickets.sent, report["expired"], self.outbox()[0]["status"]), ([], 1, "expired"))

    def test_passed_expiry_is_marked_and_not_sent_again(self):
        self.configure("tickets-1", ttl=90)
        issue = resolved_issue("SAC-1", 10)
        self.run_writer([issue], Client("tickets-1"))
        with storage.connect() as db:
            db.execute("UPDATE synapt_outbox SET expires_at='2020-01-01T00:00:00+00:00'")
        tickets = Client("tickets-1")
        report = self.run_writer([issue], tickets)
        self.assertEqual((report["expired"], tickets.sent, self.outbox()[0]["status"]), (1, [], "expired"))
        self.assertEqual(trace.events("SAC-1")[-1]["stage"], "expiry")

    def test_tickets_read_before_resolved_dates_existed_are_read_again(self):
        self.sync([resolved_issue("SAC-1", 14)])
        self.assertFalse(ticket_index.needs_full_sync())
        with storage.connect() as db:
            db.execute("UPDATE ticket_index_state SET resolved_ts=0")
        self.assertTrue(ticket_index.needs_full_sync())
        self.assertEqual(self.sync([resolved_issue("SAC-1", 14)])["changed"], 1)
        self.assertFalse(ticket_index.needs_full_sync())

    # ── SOPs ────────────────────────────────────────────────────────────────
    def test_sops_go_to_their_own_provider_and_never_expire(self):
        self.configure("tickets-1", "sops-1", ttl=90)
        self.add_sop(text="\n".join(f"Step {n}: open the account and check field {n}." for n in range(60)))
        tickets, sops = Client("tickets-1"), Client("sops-1")
        self.run_writer([resolved_issue("SAC-1", 14)], tickets, sops)
        self.assertEqual([a["filename"] for a in tickets.sent], ["SAC-1.md"])
        self.assertGreater(len(sops.sent), 2)
        for number, sent in enumerate(sops.sent, 1):
            self.assertIs(sent["has_ttl"], False)
            self.assertNotIn("ttl_days", sent)
            self.assertLessEqual(len(sent["content"]), kw.synapt_export.CONTENT_BUDGET)
            for expected in (f"SOP ID: {SOP_ID}", f"Failed Step: {STEP}", "Error: 14081", f"Part: {number} of {len(sops.sent)}"):
                self.assertIn(expected, sent["content"])
        joined = "".join(a["content"] for a in sops.sent)
        self.assertTrue(all(f"check field {n}." in joined for n in range(60)))
        again = Client("sops-1")
        self.run_writer([resolved_issue("SAC-1", 14)], Client("tickets-1"), again)
        self.assertEqual(again.sent, [])
        self.assertEqual({r["expires_at"] for r in self.outbox() if r["source_kind"] == "sop"}, {""})

    def test_without_an_id_nothing_is_sent_to_that_provider(self):
        self.add_sop()
        with patch.object(synapt, "has_credentials", return_value=True), \
                patch.object(synapt, "client", side_effect=AssertionError("no client may be made")):
            report = self.run_writer([resolved_issue("SAC-1", 14)])
            self.assertEqual(report["send_errors"], ["No Synapt provider ID is set under Connections"])
        self.configure(sops="sops-1")
        made = {}
        with patch.object(synapt, "has_credentials", return_value=True), \
                patch.object(synapt, "client", side_effect=lambda p: made.setdefault(p, Client(p))):
            self.run_writer([resolved_issue("SAC-1", 14)])
        self.assertEqual(list(made), ["sops-1"])
        self.assertEqual({r["source_kind"]: r["status"] for r in self.outbox()}, {"ticket": "queued", "sop": "indexed"})

    def test_removed_sop_is_not_sent_and_not_used(self):
        self.configure(sops="sops-1")
        self.add_sop()
        self.add_sop(OTHER_ID)
        self.run_writer([], mode="dry_run")
        with storage.connect() as db:
            db.execute("DELETE FROM uploaded_documents WHERE id=?", (OTHER_ID,))
            db.execute("UPDATE uploaded_documents SET status='indexing' WHERE id=?", (SOP_ID,))
        report = self.run_writer([], mode="dry_run")
        self.assertEqual(report["sops_removed"], 1)
        self.assertEqual({kw._sop_id(r["doc_key"]): r["status"] for r in self.outbox()},
                         {SOP_ID: "queued", OTHER_ID: "superseded"})

    def test_new_tickets_are_sent_before_sops(self):
        self.configure("tickets-1", "sops-1")
        self.add_sop()
        self.run_writer([resolved_issue("SAC-1", 1)], mode="dry_run")
        tickets, sops = Client("tickets-1"), Client("sops-1")
        kw.send(tickets, 1, kw._new_report(), sop_client=sops)
        self.assertEqual((len(tickets.sent), len(sops.sent)), (1, 0))

    # ── changing provider ───────────────────────────────────────────────────
    def test_changing_the_provider_sends_the_newest_text_again(self):
        self.configure("tickets-1")
        issue = resolved_issue("SAC-1", 3)
        self.run_writer([issue], Client("tickets-1"))
        self.configure("tickets-2")
        moved = Client("tickets-2")
        report = self.run_writer([issue], moved)
        self.assertEqual((report["retargeted"], [a["filename"] for a in moved.sent]), (1, ["SAC-1.md"]))
        self.assertEqual([(r["version"], r["provider_id"]) for r in self.outbox()], [(1, "tickets-2")])
        self.assertEqual(self.run_writer([issue], Client("tickets-2"))["retargeted"], 0)

    def test_documents_of_the_old_sync_move_to_the_new_provider_cleaned(self):
        issue = resolved_issue("SAC-1", 3)
        issue["fields"]["comment"]["comments"][0]["body"] = base.FIX.replace("Retry", "Call 787-555-1234 and retry")
        with patch.dict("os.environ", {"SYNAPT_PROVIDER_ID": "v1"}):
            kw.import_manifest({"SAC-1": {"hash": "x", "pushed": True}, "SAC-GONE-9": {"hash": "y", "pushed": True}})
            self.configure("v1")
            self.assertEqual(self.run_writer([], mode="dry_run")["retargeted"], 0)
            self.configure("tickets-1")
            moved = Client("tickets-1")
            self.run_writer([issue], moved)
        [sent] = moved.sent
        self.assertIn("Call <PHONE> and retry", sent["content"])
        self.assertEqual({r["doc_key"]: r["status"] for r in self.outbox()}, {"SAC-1": "indexed", "SAC-GONE-9": "superseded"})

    # ── settings ────────────────────────────────────────────────────────────
    def test_sops_cannot_share_a_ticket_provider(self):
        with self.assertRaisesRegex(ValueError, "own Synapt provider"):
            self.configure("same", "same")
        with patch.dict("os.environ", {"SYNAPT_PROVIDER_ID": "v1"}), self.assertRaises(ValueError):
            self.configure("", "v1")
        with self.assertRaises(ValueError):
            self.configure("bad id; drop", "")
        with self.assertRaises(ValueError):
            storage.update_settings({"synapt_ticket_ttl_days": -1}, "t")

    def test_connections_api_checks_an_id_before_saving_it(self):
        from fastapi.testclient import TestClient
        from auth_helper import sign_in
        from falloutassist_next import web
        client = TestClient(web.app)
        headers = sign_in(client)
        with patch.object(synapt, "check_provider", side_effect=synapt.SynaptError("unknown provider")):
            refused = client.put("/api/connections", json={"SYNAPT_SOP_PROVIDER_ID": "typo"}, headers=headers)
        self.assertEqual(refused.status_code, 400)
        self.assertEqual(synapt.sop_provider(), "")
        with patch.object(synapt, "check_provider", return_value={"documents": 7}) as check:
            tested = client.post("/api/connections/test-synapt", json={"provider_id": "sops-1"}, headers=headers)
            self.assertEqual(tested.json(), {"documents": 7})
            self.assertEqual(client.post("/api/connections/test-synapt", json={"provider_id": "x"}).status_code, 403)
            saved = client.put("/api/connections", json={"SYNAPT_SOP_PROVIDER_ID": "sops-1"}, headers=headers)
            self.assertEqual(saved.status_code, 200, saved.text)
            checks = check.call_count
            client.put("/api/connections", json={"SYNAPT_SOP_PROVIDER_ID": "sops-1"}, headers=headers)
            self.assertEqual(check.call_count, checks)              # unchanged: no second call to Synapt
        self.assertEqual(synapt.sop_provider(), "sops-1")

    # ── searching ───────────────────────────────────────────────────────────
    def test_sop_search_uses_only_current_sops_for_the_same_failure(self):
        self.configure(sops="sops-1")
        self.add_sop()
        self.add_sop(OTHER_ID, error="9 | Something else entirely")
        hits = [{"text": f"- SOP ID: {i}\n- Part: 1 of 1\nforged text"} for i in (SOP_ID, SOP_ID, OTHER_ID, "c" * 32)]

        class Finder:
            def chunks(self, _query, **_kwargs):
                return hits
        with patch.object(synapt, "has_credentials", return_value=True), patch.object(synapt, "client", return_value=Finder()):
            [sop] = synapt.current_sops(STEP, ERROR)
            self.assertEqual(sop["key"], f"DOC:{SOP_ID}:1")
            self.assertIn("Retry the failed step", sop["text"])
            self.assertNotIn("forged", sop["text"])
            self.assertEqual(len(synapt.current_sops(question="insurance")), 2)
            with patch.object(synapt, "verified_workarounds", return_value={"matches": [], "rejected": []}), \
                    patch.object(chat, "_local_search", return_value=[]):
                tool = {t.name: t for t in chat._tools([], "only")}["search_synapt"]
                self.assertIn(f"DOC:{SOP_ID}:1", tool.invoke({"failed_step": STEP, "error": ERROR}))
            with patch.object(synapt, "verified_workarounds", return_value={"matches": [], "rejected": []}), \
                    patch.object(chat, "_local_search", return_value=[{"key": "SAC-5"}]), \
                    patch.object(synapt, "current_sops", side_effect=synapt.SynaptTimeout("slow")):
                out = json.loads(tool.invoke({"failed_step": STEP, "error": ERROR}))
        self.assertEqual((out["results"], out["sops"], out["sop_error"]), ([{"key": "SAC-5"}], [], "SynaptTimeout"))

    def test_a_live_ticket_matches_the_cleaned_text_synapt_holds(self):
        step = "MultiLine Discount Charge -  Deactivate Quick-Upgrade"
        raw = ("Provisioning rolled back due to error 2 MSISDN already defined- External error. MSISDN ALREADY DEFINED - "
               "[Processed by PG Node: {}] in task CreateHLRSubscription")
        stored = ("Provisioning rolled back due to error 2 MSISDN already defined External error. MSISDN ALREADY DEFINED "
                  "[Processed by PG Node: prmiedapg01 2] in task CreateHLRSubscription")

        class Store:
            def chunks(self, _query, **_kwargs):
                return [{"text": f"- Failed Step: MultiLine Discount Charge Deactivate Quick Upgrade\n- Error: {stored}\n"
                                 "Jira ticket: SAC-1 (https://j/SAC-1)"}]

        def search(error):
            return synapt.verified_workarounds(f"Failed Step: {step}\nError: {error}", Store())
        self.assertEqual(search(raw.format("prmiedapg09-1"))["status"], "match")
        self.assertEqual(search(raw.format("prmiedapg09-1").replace("error 2 ", "error 3 "))["status"], "no_match")
        self.assertEqual(search("MSISDN not found")["rejected"][0]["reason"], "different error message")
        long = "HTTP PUT on resource failed " + "word " * 60
        self.assertEqual(synapt.comparable(step, long)["error"], synapt.comparable(step, long[:230] + "other ending")["error"])

    def test_ticket_search_reads_the_original_provider_until_it_is_retired(self):
        self.configure("tickets-1")
        with patch.dict("os.environ", {"SYNAPT_PROVIDER_ID": "v1"}):
            self.assertEqual([c.provider_id for c in synapt.ticket_clients()], ["tickets-1", "v1"])
        with patch.dict("os.environ"):
            os.environ.pop("SYNAPT_PROVIDER_ID", None)
            self.assertEqual([c.provider_id for c in synapt.ticket_clients()], ["tickets-1"])

        class Store:
            def __init__(self, *keys):
                self.keys = keys

            def chunks(self, _query, **_kwargs):
                if not self.keys:
                    raise synapt.SynaptTimeout("slow")
                return [{"text": f"- Failed Step: {STEP}\n- Error: {ERROR}\nJira ticket: {k} (https://j/{k})"} for k in self.keys]
        query = f"Failed Step: {STEP}\nError: {ERROR}"
        with patch.object(synapt, "ticket_clients", return_value=[Store("SAC-1", "SAC-2"), Store("SAC-2", "SAC-3")]):
            self.assertEqual([m["key"] for m in synapt.verified_workarounds(query)["matches"]], ["SAC-1", "SAC-2", "SAC-3"])
        with patch.object(synapt, "ticket_clients", return_value=[Store(), Store("SAC-3")]):
            self.assertEqual([m["key"] for m in synapt.verified_workarounds(query)["matches"]], ["SAC-3"])
        with patch.object(synapt, "ticket_clients", return_value=[Store(), Store()]), self.assertRaises(synapt.SynaptTimeout):
            synapt.verified_workarounds(query)


if __name__ == "__main__":
    unittest.main()
