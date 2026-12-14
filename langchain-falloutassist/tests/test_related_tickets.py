"""Exact live context remains separate from historical corrective evidence."""
import unittest
from unittest.mock import Mock

import requests

from falloutassist_next import fallout_context, related_tickets


def issue(key="SAC-100", **overrides):
    fields = {"status": {"name": "In Progress", "statusCategory": {"key": "indeterminate"}},
              "customfield_10860": 55500000005, "customfield_13566": "100001-200001",
              "customfield_18164": "801000000000001AAA", "updated": "2026-10-30T12:00:00Z"}
    fields.update(overrides)
    return {"key": key, "fields": fields}


class RelatedTicketTests(unittest.TestCase):
    def setUp(self):
        self.jira = Mock()
        self.jira.base_url.return_value = "https://jira.invalid"
        self.current = {"key": "SAC-100", "ticket_context": fallout_context.extract(issue())}

    def test_exact_matches_are_deduplicated_and_closed_or_other_project_records_are_excluded(self):
        shared = issue("SAC-101")
        self.jira._search.return_value = [shared, shared, issue(), issue("OTHER-1"),
            issue("SAC-102", status={"name": "Resolved"}),
            issue("SAC-103", status={"name": "Cancelled"}),
            issue("SAC-104", customfield_10860=55500000017, customfield_13566="123-456", customfield_18164=None)]
        result = related_tickets.lookup(self.jira, self.current, 5)
        self.assertEqual([ticket["key"] for ticket in result["tickets"]], ["SAC-101"])
        self.assertEqual(set(result["tickets"][0]["matched_on"]), {"msisdn", "account", "order"})
        self.assertEqual(result["tickets"][0]["relationship"], "same_order")
        # Resolved history and cancelled tickets are separate groups, never open work or repair evidence.
        self.assertEqual([ticket["key"] for ticket in result["history"]], ["SAC-102"])
        self.assertEqual([ticket["key"] for ticket in result["cancelled"]], ["SAC-103"])
        (open_query, *_), (history_query, *_) = [call.args for call in self.jira._search.call_args_list]
        self.assertIn("statusCategory = Done AND updated >= -90d", history_query)
        query, fields, limit = self.jira._search.call_args_list[0].args
        self.assertIn("statusCategory != Done", query)
        self.assertIn("key != SAC-100", query)
        self.assertIn("cf[10860] = 55500000005", query)
        self.assertIn("customfield_18164", fields)
        self.assertLessEqual(limit, 100)
        self.jira.publish_comment.assert_not_called()

    def test_only_exact_identifiers_qualify_not_partial_matches_in_description(self):
        self.jira._search.return_value = [issue("SAC-101", customfield_10860=555000000018,
            customfield_13566="100001-2000010", customfield_18164="801000000000002AAA")]
        self.assertEqual(related_tickets.lookup(self.jira, self.current, 5)["tickets"], [])

    def test_description_identifiers_work_when_custom_fields_are_empty(self):
        raw = issue("SAC-101", customfield_10860=None, customfield_13566=None, customfield_18164=None,
                    description="MSISDN: 55500000005\nBAN-CAN: 100001-200001\nOrder Id: 801000000000001AAA")
        self.jira._search.return_value = [raw]
        self.assertEqual(len(related_tickets.lookup(self.jira, self.current, 5)["tickets"]), 1)

    def test_missing_or_conflicting_reference_is_not_guessed(self):
        result = related_tickets.lookup(self.jira, {"key": "SAC-100"}, 5)
        self.assertEqual(result["status"], "skipped")
        self.jira._search.assert_not_called()
        parsed = fallout_context.extract(issue(description="MSISDN: 55500000017"))
        self.assertIn("msisdn", parsed["identifiers"]["conflicts"])
        self.jira._search.return_value = []
        related_tickets.lookup(self.jira, {"key": "SAC-100", "ticket_context": parsed}, 5)
        self.assertNotIn("55500000005", self.jira._search.call_args.args[0])

    def test_unsearchable_custom_field_has_one_text_retry_with_post_validation(self):
        response = requests.Response()
        response.status_code = 400
        self.jira._search.side_effect = [requests.HTTPError(response=response), [issue("SAC-101")],
                                         requests.HTTPError(response=response), []]
        result = related_tickets.lookup(self.jira, self.current, 5)
        self.assertEqual(result["mode"], "text_fields")
        self.assertEqual(len(result["tickets"]), 1)
        # One text retry per group (open, history), each validated against exact references.
        self.assertEqual(self.jira._search.call_count, 4)

    def test_access_failure_is_not_treated_as_no_related_tickets(self):
        response = requests.Response()
        response.status_code = 403
        self.jira._search.side_effect = requests.HTTPError(response=response)
        result = related_tickets.lookup(self.jira, self.current, 5)
        # A permission failure is reported as a failed lookup, never as "no related tickets".
        self.assertEqual(result["status"], "error")
        self.assertEqual([error["group"] for error in result["errors"]], ["open", "history"])
        self.assertEqual(self.jira._search.call_count, 2)

    def test_bounded_results_do_not_claim_a_complete_population(self):
        self.jira._search.return_value = [issue("SAC-" + str(number)) for number in range(101, 132)]
        result = related_tickets.lookup(self.jira, self.current, 2)
        self.assertEqual(len(result["tickets"]), 2)
        self.assertTrue(result["truncated"])

    def test_identifiers_never_become_failure_search_text(self):
        parsed = fallout_context.extract(issue())
        self.assertEqual(parsed["identifiers"]["values"]["account"], "100001-200001")
        canonical = fallout_context.canonical_lines(parsed)
        self.assertNotIn("55500000005", canonical)
        self.assertNotIn("100001-200001", canonical)
        self.assertNotIn("801000000000001AAA", canonical)


if __name__ == "__main__":
    unittest.main()
