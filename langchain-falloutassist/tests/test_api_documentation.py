"""Swagger/service access checks with isolated storage and no external operations."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from falloutassist_next import storage, web
from falloutassist_next.config import DEFAULTS, CONNECTION_DEFAULTS

API_KEY = 'isolated-falloutassist-api-key-for-tests-only'


class FalloutAssistApiTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        connect = storage.connect
        path = Path(temporary.name) / 'api.sqlite3'
        for target in (patch.object(storage, 'database_backend', return_value='sqlite'),
                       patch.object(storage, 'connect', side_effect=lambda: connect(path)),
                       patch.dict(os.environ, {'SESSION_SECRET': 'isolated-api-documentation-secret'})):
            target.start()
            self.addCleanup(target.stop)
        storage.initialize()
        storage.update_connection_config({'KNOWLEDGE_ROUTER_API_KEY': API_KEY}, 'tester')
        self.client = TestClient(web.app)
        self.addCleanup(self.client.close)
        self.headers = {'Authorization': 'Bearer ' + API_KEY}

    def test_swagger_groups_main_and_management_apis_and_documents_all_settings(self):
        response = self.client.get('/openapi.json')
        self.assertEqual(response.status_code, 200)
        data = response.json()
        from fastapi.openapi.models import OpenAPI
        OpenAPI.model_validate(data)
        self.assertEqual(data['info']['title'], 'FalloutAssist API')
        self.assertFalse(any(path.startswith('/api/rovo-a2a') for path in data['paths']))
        self.assertNotIn('rovo_agent_budget_seconds', data['components']['schemas']['FalloutAssistSettings']['properties'])
        self.assertEqual(data['paths']['/api/preview']['post']['tags'], ['Main APIs'])
        self.assertEqual(data['paths']['/api/progressive-reviews']['post']['tags'], ['Main APIs'])
        self.assertEqual(data['paths']['/api/ingestion/status']['get']['tags'], ['Ingestion APIs'])
        self.assertEqual(data['paths']['/api/settings']['put']['tags'], ['Configuration APIs'])
        self.assertEqual(data['paths']['/api/documents']['post']['tags'], ['Documents and SOP APIs'])
        self.assertEqual(data['paths']['/api/knowledge/jobs']['post']['security'], [{'FalloutAssistApiKey': []}])
        schemas = data['components']['schemas']
        self.assertEqual(set(schemas['FalloutAssistSettings']['properties']), set(DEFAULTS))
        self.assertEqual(set(schemas['FalloutAssistConnectionsUpdate']['properties']), set(CONNECTION_DEFAULTS))
        self.assertTrue(schemas['FalloutAssistSettings']['properties']['rovo_mcp_always_search']['default'])
        self.assertTrue(schemas['FalloutAssistConnectionsUpdate']['properties']['KNOWLEDGE_ROUTER_API_KEY']['writeOnly'])
        self.assertNotIn(API_KEY, response.text)
        self.assertEqual(self.client.get('/docs').status_code, 200)
        self.assertEqual(self.client.get('/redoc').status_code, 200)

    def test_service_key_updates_retrieval_and_scheduler_settings_without_browser_csrf(self):
        changes = {'retrieval_top_k': 30, 'rerank_pool_k': 20, 'jira_review_top_k': 5,
                   'rovo_mcp_always_search': True, 'ingest_interval_minutes': 15, 'scan_interval_minutes': 0}
        result = self.client.put('/api/settings', json=changes, headers=self.headers)
        self.assertEqual(result.status_code, 200, result.text)
        for key, value in changes.items():
            self.assertEqual(storage.settings()[key], value)
        self.assertEqual(self.client.put('/api/settings', json=changes).status_code, 401)
        self.assertEqual(self.client.put('/api/settings', json=changes,
            headers={'Authorization': 'Bearer invalid'}).status_code, 401)
        invalid = self.client.put('/api/settings', json={'retrieval_top_k': 1}, headers=self.headers)
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(storage.settings()['retrieval_top_k'], 30)

    def test_retired_oauth_endpoints_are_absent_and_old_agent_settings_are_hidden(self):
        self.assertEqual(self.client.get('/api/rovo-a2a', headers=self.headers).status_code, 404)
        self.assertEqual(self.client.post('/api/rovo-a2a/preview', json={}, headers=self.headers).status_code, 404)
        with storage.connect() as db:
            db.execute("INSERT INTO settings(key,value_json,changed_at) VALUES (?,?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                       ('rovo_agent_budget_seconds', '30', storage.utc_now()))
        self.assertNotIn('rovo_agent_budget_seconds', self.client.get('/api/settings', headers=self.headers).json())
        result = self.client.post('/api/knowledge/jobs', json={'issue_key':'SAC-100','source_keys':['SAC-101']}, headers=self.headers)
        self.assertEqual(result.status_code, 400)

    def test_service_can_update_jql_and_read_masked_connections(self):
        jql = 'project = SAC AND status in (Resolved, Closed)'
        result = self.client.put('/api/connections', json={'JIRA_INGEST_JQL': jql}, headers=self.headers)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()['values']['JIRA_INGEST_JQL'], jql)
        self.assertTrue(result.json()['secrets']['KNOWLEDGE_ROUTER_API_KEY'])
        self.assertNotIn(API_KEY, result.text)

    def test_agent_chat_endpoint_uses_read_only_chat_service(self):
        from falloutassist_next import agent_chat
        expected = {'answer': 'Review queued', 'issue_key': 'SAC-123',
                    'job': {'id': 'a' * 32, 'issue_key': 'SAC-123', 'status': 'queued'}}
        with patch.object(agent_chat, 'respond', return_value=expected) as respond:
            result = self.client.post('/api/agent-chat', json={'message': 'SAC-123'}, headers=self.headers)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json(), expected)
            respond.assert_called_once_with('SAC-123', '', '', 'falloutassist_api')

    def test_terra_configuration_masks_key_and_rejects_bad_effort(self):
        changes = {'CHAT_PROVIDER': 'openai', 'OPENAI_CHAT_MODEL': 'gpt-6.1-terra',
                   'OPENAI_CHAT_REASONING_EFFORT': 'low', 'OPENAI_API_KEY': 'test-secret-key'}
        result = self.client.put('/api/connections', json=changes, headers=self.headers)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()['values']['CHAT_PROVIDER'], 'openai')
        self.assertTrue(result.json()['secrets']['OPENAI_API_KEY'])
        self.assertNotIn('test-secret-key', result.text)
        bad = self.client.put('/api/connections', json={'OPENAI_CHAT_REASONING_EFFORT': 'unsupported'}, headers=self.headers)
        self.assertEqual(bad.status_code, 400)

    def test_azure_terra_settings_are_masked_and_validated(self):
        changes = {'CHAT_PROVIDER': 'azure_responses', 'AZURE_RESPONSES_ENDPOINT': 'https://example.openai.azure.com',
                   'AZURE_RESPONSES_DEPLOYMENT': 'team-terra', 'AZURE_RESPONSES_REASONING_EFFORT': 'low',
                   'AZURE_RESPONSES_API_KEY': 'azure-secret'}
        result = self.client.put('/api/connections', json=changes, headers=self.headers)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertTrue(result.json()['secrets']['AZURE_RESPONSES_API_KEY'])
        self.assertNotIn('azure-secret', result.text)
        invalid = self.client.put('/api/connections', json={'AZURE_RESPONSES_ENDPOINT': 'https://example.com/openai/v1'}, headers=self.headers)
        self.assertEqual(invalid.status_code, 400)

    def test_saving_a_replacement_key_revokes_the_previous_key(self):
        replacement = 'replacement-falloutassist-key-for-tests-only'
        self.assertEqual(self.client.put('/api/connections', json={'KNOWLEDGE_ROUTER_API_KEY': replacement},
                                         headers=self.headers).status_code, 200)
        self.assertEqual(self.client.get('/api/settings', headers=self.headers).status_code, 401)
        self.assertEqual(self.client.get('/api/settings', headers={'Authorization': 'Bearer ' + replacement}).status_code, 200)

    def test_status_reports_persisted_totals_and_latest_new_updated_counts(self):
        for key, kind, tier in (('SAC-100', 'ticket', 'high'), ('SAC-101', 'ticket', 'low'), ('DOC:sample:1', 'doc', 'high')):
            storage.upsert_document({'source_key': key, 'source_type': kind, 'issue_updated': 'today',
                'summary': 'Example', 'step': 'Step', 'error': 'Error', 'body': 'Update the enrollment ID in Salesforce',
                'url': '', 'content_hash': key, 'metadata': {}}, tier, [])
        storage.audit('tester', 'ingest_completed', 'jira', {'fetched': 3, 'new_documents': 2,
            'updated_documents': 1, 'removed_documents': 0, 'skipped': 0})
        response = self.client.get('/api/ingestion/status', headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['totals'], {'stored': 2, 'searchable': 1, 'excluded': 1})
        self.assertEqual(response.json()['last_completed_run']['new_documents'], 2)
        self.assertEqual(response.json()['last_completed_run']['updated_documents'], 1)
        self.assertIn('retrieval_top_k', response.json()['configuration']['settings'])

    def test_service_ingestion_passes_explicit_mode_without_a_live_jira_call(self):
        with patch.object(web, 'ingest_once', return_value={'ok': True, 'new_documents': 2}) as ingest:
            response = self.client.post('/api/ingest', json={'full': False}, headers=self.headers)
            self.assertEqual(response.status_code, 200)
            ingest.assert_called_once_with('falloutassist_api', full=False)

    def test_knowledge_job_uses_required_bearer_key_and_preserves_async_contract(self):
        self.assertEqual(self.client.post('/api/knowledge/jobs', json={'issue_key': 'SAC-100'}).status_code, 401)
        with patch.object(web.knowledge_router, 'submit', return_value={
            'job_id': 'a' * 32, 'issue_key': 'SAC-100', 'status': 'queued', 'deduplicated': False}) as submit:
            response = self.client.post('/api/knowledge/jobs', json={'issue_key': 'sac-100'}, headers=self.headers)
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json()['status_url'], '/api/knowledge/jobs/' + 'a' * 32)
            submit.assert_called_once_with('SAC-100', 'knowledge_agent')

    def test_progressive_preview_returns_partial_results_without_posting(self):
        partial = {'id': 'a' * 32, 'issue_key': 'SAC-100', 'status': 'running',
                   'review_status': 'completed', 'result': {'comment_body': 'Local fix'},
                   'comment_status': 'not_requested'}
        with patch.object(web.progressive_reviews, 'submit', return_value=partial) as submit:
            response = self.client.post('/api/progressive-reviews', json={'issue_key': 'SAC-100'}, headers=self.headers)
            self.assertEqual(response.status_code, 202)
            self.assertEqual(response.json()['result']['comment_body'], 'Local fix')
            submit.assert_called_once_with('SAC-100', 'falloutassist_api', publish=False)
            submit.reset_mock()
            response = self.client.post('/api/progressive-reviews', json={'issue_key': 'SAC-100', 'publish': True},
                                        headers=self.headers)
            self.assertEqual(response.status_code, 202)
            submit.assert_called_once_with('SAC-100', 'falloutassist_api', publish=True)
            submit.reset_mock()
            response = self.client.post('/api/progressive-reviews', json={'issue_key': 'SAC-100', 'publish': 'yes'},
                                        headers=self.headers)
            self.assertEqual(response.status_code, 400)
            submit.assert_not_called()
        with patch.object(web.progressive_reviews, 'public_job', return_value=partial), \
             patch.object(web.progressive_reviews, 'dispatch'):
            response = self.client.get('/api/progressive-reviews/' + 'a' * 32, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['review_status'], 'completed')
        with patch.object(storage, 'progressive_review_for_investigation', return_value='a' * 32), \
             patch.object(web.progressive_reviews, 'public_job', return_value=partial):
            response = self.client.get('/api/progressive-reviews', params={
                'issue_key': 'SAC-100', 'investigation_id': 'b' * 32}, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['job']['id'], 'a' * 32)


if __name__ == '__main__':
    unittest.main()
