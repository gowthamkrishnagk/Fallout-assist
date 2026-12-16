"""The page behind "Copy the resolution format": 8010's table, pre-fill and copy."""

import unittest
from unittest.mock import Mock, patch

import requests
from fastapi.testclient import TestClient
from itsdangerous import URLSafeSerializer

from falloutassist_next import resolution_page, web, workflow
from falloutassist_next.legacy8010 import watable

DESCRIPTION = ("Summary: ORDER_FALLOUT\nBAN-CAN: 123456-20000001\nMSISDN: 17875550100\n"
               "Order Type: Change\nOrder Reason: Change Plan\nStep: Update Status\n")
COMMENT = ("*💡 Suggested workaround* — matched SAC-100 · High confidence\n\n=== FIX ===\n"
           "Root Cause: The plan status is stale\n"
           f"1. {workflow._wiki('Set plan_status [Active] in Aria.')}\n2. Retry the failed step.\n=== END ===\n\n"
           "*Closing this ticket?*")
LABELS = ["Order Type Failed", "BAN CAN", "MSISDN", "Cause", "Category",
          "Solution applied", "System modified", "Customer action"]


class TemplateTests(unittest.TestCase):
    def test_posted_fix_fills_the_eight_rows(self):
        template, prefilled = resolution_page.build_template(DESCRIPTION, COMMENT)
        rows = dict(watable.rows(template))
        self.assertTrue(prefilled)
        self.assertEqual(sorted(rows), sorted(LABELS))
        self.assertEqual(rows["BAN CAN"], "123456-20000001")
        self.assertEqual(rows["MSISDN"], "17875550100")
        self.assertIn("plan status is stale", rows["Cause"])
        self.assertIn("Retry the failed step", rows["Solution applied"])
        self.assertIn("plan_status [Active]", rows["Solution applied"])     # no wiki backslashes
        self.assertEqual(rows["System modified"], "Aria")

    def test_no_fix_leaves_rows_for_the_engineer(self):
        template, prefilled = resolution_page.build_template(DESCRIPTION, "No reliable workaround found")
        rows = dict(watable.rows(template))
        self.assertFalse(prefilled)
        self.assertEqual(sorted(rows), sorted(LABELS))
        self.assertEqual(rows["MSISDN"], "17875550100")
        self.assertEqual((rows["Cause"], rows["Solution applied"]), ("", ""))

    def test_ticket_text_is_escaped_and_never_expanded(self):
        page = resolution_page.render("SAC-1", "|Cause|<script>alert(1)</script> __TEMPLATE__|", True, "SAC-2")
        self.assertNotIn("<script>alert(1)", page)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt; __TEMPLATE__", page)


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.jira = Mock()
        self.jira.issue.return_value = ({}, {"key": "SAC-999", "query_text": DESCRIPTION})
        for item in (patch.object(web, "feedback_secret", return_value="test-secret"),
                     patch.object(web.registry, "get", return_value=self.jira),
                     patch.object(web.storage, "publication", return_value={"investigation_id": "i1"}),
                     patch.object(web.storage, "investigation", return_value={"comment_body": COMMENT})):
            item.start()
            self.addCleanup(item.stop)
        self.client = TestClient(web.app)          # not entered: no lifespan, no database
        self.addCleanup(self.client.close)

    def get(self, vote="format", candidate="SAC-100"):
        token = URLSafeSerializer("test-secret", salt="falloutassist-feedback-v1").dumps(
            {"issue": "SAC-999", "candidate": candidate, "vote": vote})
        return self.client.get(f"/resolution/{token}")

    def test_signed_link_opens_the_prefilled_table_with_a_copy_button(self):
        response = self.get()
        self.assertEqual(response.status_code, 200)
        for text in ('id="copy"', "text/html", "execCommand('copy')", "Solution applied", "SAC-100", "17875550100"):
            self.assertIn(text, response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_sop_passage_id_is_not_shown(self):
        self.assertNotIn("doc:abc", self.get(candidate="doc:abc#1").text)

    def test_wrong_or_forged_links_are_refused(self):
        self.assertEqual(self.get(vote="up").status_code, 400)
        self.assertEqual(self.client.get("/resolution/forged").status_code, 400)

    def test_jira_outage_is_explained(self):
        self.jira.issue.side_effect = requests.ConnectionError("down")
        response = self.get()
        self.assertEqual(response.status_code, 502)
        self.assertIn("Jira could not be reached", response.text)


if __name__ == "__main__":
    unittest.main()
