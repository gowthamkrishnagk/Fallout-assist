import unittest
from unittest.mock import patch

from falloutassist_next import agent_chat


class AgentChatTests(unittest.TestCase):
    def test_missing_key_asks_for_ticket_without_model_or_job(self):
        with patch.object(agent_chat.progressive_reviews, 'submit') as submit:
            result = agent_chat.respond('help me')
            self.assertIsNone(result['job'])
            submit.assert_not_called()

    def test_ticket_review_falls_back_if_model_unavailable_and_is_read_only(self):
        job = {'id': 'a' * 32, 'issue_key': 'SAC-123', 'status': 'queued'}
        with patch.object(agent_chat.storage, 'settings', return_value={'temperature': 0.1}), \
             patch.object(agent_chat, 'chat_model', side_effect=RuntimeError('offline')), \
             patch.object(agent_chat.progressive_reviews, 'submit', return_value=job) as submit:
            result = agent_chat.respond('Please review SAC-123')
            self.assertEqual(result['job'], job)
            submit.assert_called_once_with('SAC-123', 'open-access', publish=False)

    def test_followup_reuses_previous_job(self):
        job = {'id': 'a' * 32, 'issue_key': 'SAC-123', 'status': 'completed'}
        with patch.object(agent_chat.storage, 'settings', return_value={'temperature': 0.1}), \
             patch.object(agent_chat, 'chat_model', side_effect=RuntimeError('offline')), \
             patch.object(agent_chat.progressive_reviews, 'public_job', return_value=job), \
             patch.object(agent_chat.progressive_reviews, 'submit') as submit:
            result = agent_chat.respond('show the evidence', 'SAC-123', job['id'])
            self.assertEqual(result['job'], job)
            submit.assert_not_called()

    def test_ambiguous_ticket_request_is_not_executed(self):
        with patch.object(agent_chat.progressive_reviews, 'submit') as submit:
            result = agent_chat.respond('compare SAC-123 and SAC-456')
            self.assertIsNone(result['job'])
            submit.assert_not_called()

    def test_tool_invocation_uses_existing_read_only_job(self):
        job = {'id': 'a' * 32, 'issue_key': 'SAC-123', 'status': 'queued'}
        def fake_agent(**kwargs):
            class Agent:
                def invoke(self, *args, **kwargs2):
                    kwargs['tools'][0].invoke({'issue_key': 'SAC-123'})
                    return {}
            return Agent()
        with patch.object(agent_chat.storage, 'settings', return_value={'temperature': 0.1}), \
             patch.object(agent_chat, 'chat_model', return_value=object()), \
             patch.object(agent_chat, 'create_agent', side_effect=fake_agent), \
             patch.object(agent_chat.progressive_reviews, 'submit', return_value=job) as submit:
            result = agent_chat.respond('SAC-123')
            self.assertEqual(result['job'], job)
            submit.assert_called_once_with('SAC-123', 'open-access', publish=False)

    def test_inflow_uses_saved_filter_and_does_not_start_review(self):
        jira = unittest.mock.Mock()
        jira._search.return_value = [{'key': 'SAC-123', 'fields': {'summary': 'A failure',
            'status': {'name': 'Open'}, 'created': 'today', 'updated': 'today'}}]
        with patch.object(agent_chat, 'config_value', return_value='project = SAC ORDER BY created DESC'), \
             patch.object(agent_chat.registry, 'get', return_value=jira), \
             patch.object(agent_chat.progressive_reviews, 'submit') as submit:
            result = agent_chat.respond('show inflow tickets')
            self.assertEqual(result['inflow']['tickets'][0]['key'], 'SAC-123')
            self.assertEqual(result['inflow']['tickets'][0]['status'], 'Open')
            jira._search.assert_called_once_with('project = SAC ORDER BY created DESC', 'summary,status,created,updated', 10)
            submit.assert_not_called()

    def test_inflow_failure_is_distinct_from_empty_results(self):
        jira = unittest.mock.Mock()
        jira._search.side_effect = TimeoutError()
        with patch.object(agent_chat, 'config_value', return_value='project = SAC'), \
             patch.object(agent_chat.registry, 'get', return_value=jira):
            self.assertEqual(agent_chat.respond('show incoming tickets')['inflow']['status'], 'timeout')

    def test_explicit_ticket_is_reviewed_even_if_message_mentions_inflow(self):
        job = {'id': 'a' * 32, 'issue_key': 'SAC-123', 'status': 'queued'}
        with patch.object(agent_chat.storage, 'settings', return_value={'temperature': 0.1}), \
             patch.object(agent_chat, 'chat_model', side_effect=RuntimeError('offline')), \
             patch.object(agent_chat.progressive_reviews, 'submit', return_value=job) as submit:
            result = agent_chat.respond('review inflow ticket SAC-123')
            self.assertEqual(result['job'], job)
            submit.assert_called_once_with('SAC-123', 'open-access', publish=False)


if __name__ == '__main__':
    unittest.main()
