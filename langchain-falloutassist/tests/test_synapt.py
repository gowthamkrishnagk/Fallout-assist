import json
import unittest

import httpx

from falloutassist_next import synapt
from falloutassist_next.synapt import SynaptClient, SynaptError

URL = "https://synapt.test/api/mcp"


class FakeSynapt:
    def __init__(self, sse=False, need_session=False, token_form_only=False):
        self.sse, self.need_session, self.form_only = sse, need_session, token_form_only
        self.token_calls = 0
        self.calls = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/generate_token"):
            self.token_calls += 1
            if self.form_only and request.headers["content-type"].startswith("application/json"):
                return httpx.Response(422, json={"detail": "form expected"})
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
        assert request.headers["authorization"] == "Bearer tok"
        body = json.loads(request.content)
        self.calls.append(body)
        if body["method"].startswith("notifications/"):
            assert "id" not in body
            return httpx.Response(202)
        if self.need_session and body["method"] != "initialize" \
                and "mcp-session-id" not in request.headers:
            return httpx.Response(400, text="Bad Request: missing session id")
        if body["method"] == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {}},
                                  headers={"mcp-session-id": "s1"})
        if body["method"] == "tools/list":
            result = {"tools": [{"name": "trident_query", "inputSchema": {
                "properties": {"query": {}, "provider_id": {}}, "required": ["query"]}}]}
        elif body["params"]["name"] == "pre_register":
            result = {"content": [{"type": "text", "text": json.dumps({"task_id": "t1"})}]}
        else:
            args = dict(body["params"]["arguments"])
            assert args.pop("task_id") == "t1"
            result = {"content": [{"type": "text", "text": json.dumps({"echo": args})}]}
        payload = {"jsonrpc": "2.0", "id": body["id"], "result": result}
        if self.sse:
            return httpx.Response(200, text=f"event: message\ndata: {json.dumps(payload)}\n\n",
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=payload)


def make(fake):
    return SynaptClient(mcp_url=URL, client_id="id", client_secret="secret",
                        provider_id="falloutassistdemo",
                        http=httpx.Client(transport=httpx.MockTransport(fake)))


class SynaptClientTests(unittest.TestCase):
    def test_call_scopes_provider_and_reuses_token(self):
        fake = FakeSynapt()
        c = make(fake)
        self.assertEqual(c.query("err")["echo"],
                         {"question": "err", "provider_id": "falloutassistdemo"})
        c.stats()
        self.assertEqual(fake.token_calls, 1)
        self.assertEqual(fake.calls[0]["method"], "tools/call")

    def test_sse_reply(self):
        c = make(FakeSynapt(sse=True))
        self.assertEqual(c.list_tools()[0]["name"], "trident_query")

    def test_session_handshake_when_required(self):
        fake = FakeSynapt(need_session=True)
        c = make(fake)
        self.assertEqual(c.query("x")["echo"]["question"], "x")
        self.assertIn("initialize", [b["method"] for b in fake.calls])

    def test_token_form_fallback(self):
        fake = FakeSynapt(token_form_only=True)
        make(fake).stats()
        self.assertEqual(fake.token_calls, 2)

    def test_write_tools_blocked_by_default(self):
        with self.assertRaises(SynaptError):
            make(FakeSynapt()).call("trident_ingest", {"content": "x"})

    def test_missing_credentials_message_has_no_secret(self):
        c = SynaptClient(mcp_url=URL, client_id="", client_secret="",
                         http=httpx.Client(transport=httpx.MockTransport(FakeSynapt())))
        with self.assertRaises(SynaptError) as ctx:
            c.stats()
        self.assertIn("SYNAPT_CLIENT_ID", str(ctx.exception))


def chunk(step, code, error, key, steps, order_type="Sales"):
    """Chunk text in the exact shape Synapt returns for an exported SOP."""
    code_line = f"Error Code: {code}\n" if code else ""
    return {"chunk_id": f"chunk_{key}", "score": 0.8, "text": (
        f"# 57f0_416d.md\n\n## Page 1\n\nOrder fallout workaround: {step} — {error}\n\n"
        f"### Failure signature\n\nFailed Step: {step}\nError: {error}\n{code_line}"
        f"Order Type: {order_type}\nOrder Reason: Existing\n\n### Cause\n\nsome cause\n\n"
        f"### Workaround steps\n\n" + "\n".join(steps) + "\n\n### Source\n\n"
        f"Jira ticket: {key} (https://example.atlassian.net/browse/{key})\nStatus: Closed\n\nJira")}


class FakeChunks:
    def __init__(self, hits):
        self.hits, self.probes = hits, []

    def chunks(self, text, **kw):
        self.probes.append(text)
        return self.hits


DEVICE = chunk("Create Subscription (Matrixx) Prepaid", "11",
               "Device not found (ExternalId=No SIM Card found in Matrixx for )", "SAC-900107",
               ["Complete the step despite the Device not found error in Matrixx."])
CREDIT = chunk("Send Advance Service Credit (Aria)", "14047",
               "Invalid client plan instance identifier", "SAC-900106",
               ["Retry the failed step", "Create commercial aria step was skipped"])


class VerifiedWorkaroundTests(unittest.TestCase):
    def test_parse_chunk_reads_signature_steps_and_source(self):
        src = synapt.parse_chunk(CREDIT["text"])
        self.assertEqual(src["step"], "Send Advance Service Credit (Aria)")
        self.assertEqual(src["error"], "14047 | Invalid client plan instance identifier")
        self.assertEqual(src["key"], "SAC-900106")
        self.assertEqual(src["steps"], ["Retry the failed step", "Create commercial aria step was skipped"])

    def test_parse_chunk_without_hash_headings(self):
        # Live shape seen for SAC-900101: bare heading lines, no blank lines.
        text = ("Order fallout workaround: Cancel Addon WITH PRORATION in Aria\nFailure signature\n"
                "Failed Step: Cancel Addon WITH PRORATION in Aria\n"
                "Error: ReliesOn item should be disconnected\nOrder Type: Change\n"
                "Cause\nhe add-on couldn't be cancelled\nWorkaround steps\n"
                "Open the ReliesOn item referenced in the error.\n"
                "Change its Action field to Disconnect.\nRetry the failed orchestration step.\n"
                "Source\nJira ticket: SAC-900101 (https://example.atlassian.net/browse/SAC-900101)\n")
        src = synapt.parse_chunk(text)
        self.assertEqual(src["steps"], ["Open the ReliesOn item referenced in the error.",
                                        "Change its Action field to Disconnect.",
                                        "Retry the failed orchestration step."])
        self.assertEqual(src["cause"], "he add-on couldn't be cancelled")
        self.assertEqual(src["key"], "SAC-900101")

    def test_same_failure_is_kept(self):
        fake = FakeChunks([CREDIT, DEVICE])
        out = synapt.verified_workarounds(
            "Failed Step: Send Advance Service Credit (Aria)\n"
            "Error: 14047 | Invalid client plan instance identifier\nOrder Type: Sales\n"
            "Order Reason: Existing", client=fake)
        self.assertEqual(out["status"], "match")
        self.assertEqual([m["key"] for m in out["matches"]], ["SAC-900106"])
        self.assertEqual(out["rejected"][0]["reason"], "different failed step")
        self.assertIn("Failed Step: Send Advance Service Credit (Aria)", fake.probes[0])

    def test_unseen_error_on_same_step_is_no_match(self):
        # The live pilot case: Synapt answered this with SAC-900107's fix at 0.84.
        out = synapt.verified_workarounds(
            "Failed Step: Create Subscription (Matrixx) Prepaid\n"
            "Error: 77 | Wallet balance threshold profile not provisioned", client=FakeChunks([DEVICE]))
        self.assertEqual(out["status"], "no_match")
        self.assertEqual(out["matches"], [])
        self.assertEqual(out["rejected"][0]["reason"], "different error code")

    def test_same_code_different_message_is_no_match(self):
        out = synapt.verified_workarounds(
            "Failed Step: Send Advance Service Credit (Aria)\n"
            "Error: 14047 | Plan instance already cancelled", client=FakeChunks([CREDIT]))
        self.assertEqual(out["status"], "no_match")
        self.assertEqual(out["rejected"][0]["reason"], "different error message")

    def test_order_type_mismatch_is_no_match(self):
        out = synapt.verified_workarounds(
            "Failed Step: Send Advance Service Credit (Aria)\n"
            "Error: 14047 | Invalid client plan instance identifier\nOrder Type: Disconnect",
            client=FakeChunks([CREDIT]))
        self.assertEqual(out["status"], "no_match")

    def test_unstated_order_reason_is_not_assumed_to_match(self):
        # Same rule as quality.same_failure everywhere in the app: when the source is
        # scoped to an order reason, the query must state the same one.
        out = synapt.verified_workarounds(
            "Failed Step: Send Advance Service Credit (Aria)\n"
            "Error: 14047 | Invalid client plan instance identifier\nOrder Type: Sales",
            client=FakeChunks([CREDIT]))
        self.assertEqual(out["status"], "no_match")
        self.assertEqual(out["rejected"][0]["reason"], "order type or reason does not match")

    def test_free_text_query_is_never_verified(self):
        out = synapt.verified_workarounds("how do I fix aria credit errors?",
                                          client=FakeChunks([CREDIT]))
        self.assertEqual(out["status"], "unstructured_query")
        self.assertEqual(out["matches"], [])


if __name__ == "__main__":
    unittest.main()
