"""Confidence-based Jira publication behavior."""

import unittest
from time import monotonic
from unittest.mock import patch

from falloutassist_next import workflow


class PublishConfidenceTests(unittest.TestCase):
    def setUp(self):
        for target in (patch.object(workflow.storage, "claim_lease", return_value=True),
                       patch.object(workflow.storage, "release_lease")):
            target.start()
            self.addCleanup(target.stop)

    def test_medium_confidence_comment_contains_action_and_review_caveat(self):
        step = {
            "text": "Resolve the failed create order, then resend the ChangeMsisdn order.",
            "source_key": "SAC-900104",
            "source_excerpt": "Resolve the create order, then send the ChangeMsisdn order.",
        }
        state = {
            "settings": {"public_base_url": "https://falloutassist.example"},
            "issue": {"key": "SAC-900105"},
            "rule": None,
            "tier": "medium",
            "draft": {"decline": False, "steps": [step]},
            "supervisor_result": {
                "confidence": "medium", "draft": {"decline": False, "steps": [step]},
            },
            "candidates": [{
                "key": "SAC-900104", "url": "https://jira.example/browse/SAC-900104",
                "composite_score": 0.875,
            }],
            "history": {},
            "review_required": True,
            "reasons": ["Historical procedures need prerequisite comparison before execution"],
            "retrieval_route": [{"stage": "rovo_mcp", "status": "timeout"}],
        }

        with patch.object(workflow, "feedback_secret", return_value=""):
            result = workflow._comment(state)

        self.assertIn("Suggested workaround", result["comment_body"])
        self.assertIn(step["text"], result["comment_body"])
        self.assertIn("Medium confidence", result["comment_body"])
        self.assertIn("Verify the order", result["comment_body"])
        self.assertIn("Human review required", result["comment_body"])
        self.assertIn("Historical procedures differ", result["comment_body"])
        self.assertIn("Rovo search timed out", result["comment_body"])

    def test_low_confidence_posts_review_notice_when_publishing_is_enabled(self):
        state = {
            "settings": {"publish_enabled": True, "dry_run": False,
                         "public_base_url": "https://falloutassist.example"},
            "publish_requested": True, "tier": "low", "id": "review-id",
            "issue_key": "SAC-900105", "actor": "tester",
            "issue": {"key": "SAC-900105", "updated": "2026-10-20T12:00:00Z"},
            "comment_body": "Low confidence: human review required", "review_required": True,
        }
        with patch.object(workflow, "feedback_secret", return_value="test-secret"), \
             patch.object(workflow.storage, "publication", return_value=None), \
             patch.object(workflow.storage, "get_state", return_value="0"), \
             patch.object(workflow.storage, "save_publication"), \
             patch.object(workflow.storage, "update_investigation_status") as update, \
             patch.object(workflow.storage, "audit"), \
             patch.object(workflow, "_jira") as factory:
            jira = factory.return_value
            jira.existing_comment.return_value = None
            jira.publish_comment.return_value = "comment-123"
            result = workflow._publish(state)

        self.assertEqual(result, {"status": "published", "comment_id": "comment-123"})
        update.assert_called_once_with("review-id", "published")
        jira.publish_comment.assert_called_once_with("SAC-900105", state["comment_body"], "")

    def test_medium_confidence_publishes_when_scan_publishing_is_enabled(self):
        state = {
            "settings": {"publish_enabled": True, "dry_run": False,
                         "public_base_url": "https://falloutassist.example"},
            "publish_requested": True, "tier": "medium", "id": "publish-id", "review_required": True,
            "issue_key": "SAC-900105", "actor": "tester",
            "issue": {"key": "SAC-900105", "updated": "2026-10-20T12:00:00Z"},
            "comment_body": "Suggested workaround — medium confidence",
        }
        with patch.object(workflow, "feedback_secret", return_value="test-secret"), \
             patch.object(workflow.storage, "publication", return_value=None), \
             patch.object(workflow.storage, "get_state", return_value="0"), \
             patch.object(workflow.storage, "save_publication") as save_publication, \
             patch.object(workflow.storage, "update_investigation_status") as update, \
             patch.object(workflow.storage, "audit"), \
             patch.object(workflow, "_jira") as jira_factory:
            jira = jira_factory.return_value
            jira.existing_comment.return_value = None
            jira.publish_comment.return_value = "comment-123"

            result = workflow._publish(state)

        self.assertEqual(result, {"status": "published", "comment_id": "comment-123"})
        jira.publish_comment.assert_called_once_with("SAC-900105", state["comment_body"], "")
        save_publication.assert_called_once()
        update.assert_called_once_with("publish-id", "published")

    def test_investigation_timeout_still_allows_a_review_notice_to_be_posted(self):
        state = {"settings": {"publish_enabled": True, "dry_run": False,
                              "public_base_url": "https://falloutassist.example"},
                 "publish_requested": True, "tier": "low", "review_required": True,
                 "routing_applied": True, "deadline": monotonic() - 1,
                 "id": "timeout-id", "issue_key": "SAC-900105", "actor": "tester",
                 "issue": {"key": "SAC-900105", "updated": "2026-10-20T12:00:00Z"},
                 "comment_body": "Low confidence: human review required"}
        with patch.object(workflow, "feedback_secret", return_value="test-secret"), \
             patch.object(workflow.storage, "publication", return_value=None), \
             patch.object(workflow.storage, "get_state", return_value="0"), \
             patch.object(workflow.storage, "save_publication"), \
             patch.object(workflow.storage, "update_investigation_status"), \
             patch.object(workflow.storage, "audit"), \
             patch.object(workflow, "_jira") as factory:
            factory.return_value.existing_comment.return_value = None
            factory.return_value.publish_comment.return_value = "comment-123"
            result = workflow._publish(state)
        self.assertEqual(result["status"], "published")
        factory.return_value.publish_comment.assert_called_once()

    def test_disabling_publishing_while_progressive_review_runs_prevents_write(self):
        state = {"settings": {"publish_enabled": True, "dry_run": False},
                 "publish_requested": True, "recheck_publish_settings": True,
                 "issue_key": "SAC-900105"}
        with patch.object(workflow.storage, "settings", return_value={"publish_enabled": False, "dry_run": False}), \
             patch.object(workflow, "_jira") as jira:
            result = workflow._publish_impl(state)
        self.assertEqual(result["status"], "preview")
        jira.assert_not_called()


if __name__ == "__main__":
    unittest.main()
