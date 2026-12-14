import unittest
from unittest.mock import patch

from falloutassist_next import agent


class ChatModelConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.values = {
            'CHAT_PROVIDER': 'azure', 'AZURE_OPENAI_ENDPOINT': 'https://example.openai.azure.com',
            'AZURE_OPENAI_API_KEY': 'azure-test-key', 'AZURE_OPENAI_CHAT_DEPLOYMENT': 'existing',
            'AZURE_OPENAI_API_VERSION': '2024-10-21', 'OPENAI_API_KEY': 'test-key',
            'OPENAI_CHAT_MODEL': 'gpt-6.1-terra', 'OPENAI_CHAT_REASONING_EFFORT': 'medium',
            'AZURE_RESPONSES_ENDPOINT': 'https://terra-resource.openai.azure.com',
            'AZURE_RESPONSES_API_KEY': 'azure-terra-key', 'AZURE_RESPONSES_DEPLOYMENT': 'team-terra',
            'AZURE_RESPONSES_REASONING_EFFORT': 'medium',
        }
        self.config = patch.object(agent, 'config_value', side_effect=self.values.__getitem__)
        self.config.start()
        self.addCleanup(self.config.stop)

    def test_azure_preserves_existing_settings(self):
        with patch.object(agent, 'AzureChatOpenAI') as constructor:
            agent.chat_model(0.1)
            self.assertEqual(constructor.call_args.kwargs['azure_deployment'], 'existing')
            self.assertEqual(constructor.call_args.kwargs['temperature'], 0.1)

    def test_terra_responses_reasoning_excludes_temperature(self):
        self.values['CHAT_PROVIDER'] = 'openai'
        with patch.object(agent, 'ChatOpenAI') as constructor:
            agent.chat_model(0.1)
            options = constructor.call_args.kwargs
            self.assertEqual(options['model'], 'gpt-6.1-terra')
            self.assertTrue(options['use_responses_api'])
            self.assertEqual(options['reasoning'], {'effort': 'medium'})
            self.assertNotIn('temperature', options)
            self.assertFalse(options['store'])

    def test_terra_none_allows_temperature(self):
        self.values.update(CHAT_PROVIDER='openai', OPENAI_CHAT_REASONING_EFFORT='none')
        with patch.object(agent, 'ChatOpenAI') as constructor:
            agent.chat_model(0.2)
            self.assertEqual(constructor.call_args.kwargs['temperature'], 0.2)

    def test_terra_rejects_invalid_settings(self):
        self.values.update(CHAT_PROVIDER='openai', OPENAI_CHAT_REASONING_EFFORT='invented')
        with self.assertRaises(RuntimeError):
            agent.chat_model(0.1)

    def test_real_langchain_constructs_structured_and_tool_runnables(self):
        self.values['CHAT_PROVIDER'] = 'openai'
        model = agent.chat_model(0.1)
        self.assertIsNotNone(model.with_structured_output(agent.DraftResponse))
        self.assertIsNotNone(model.bind_tools([agent.DraftResponse]))

    def test_azure_terra_uses_responses_with_deployment_and_no_temperature(self):
        self.values['CHAT_PROVIDER'] = 'azure_responses'
        with patch.object(agent, 'ChatOpenAI') as constructor:
            agent.chat_model(0.1)
            options = constructor.call_args.kwargs
            self.assertEqual(options['base_url'], 'https://terra-resource.openai.azure.com/openai/v1/')
            self.assertEqual(options['model'], 'team-terra')
            self.assertTrue(options['use_responses_api'])
            self.assertEqual(options['reasoning'], {'effort': 'medium'})
            self.assertFalse(options['store'])
            self.assertNotIn('temperature', options)

    def test_azure_terra_none_effort_and_invalid_endpoint(self):
        self.values.update(CHAT_PROVIDER='azure_responses', AZURE_RESPONSES_REASONING_EFFORT='none')
        with patch.object(agent, 'ChatOpenAI') as constructor:
            agent.chat_model(0.2)
            self.assertEqual(constructor.call_args.kwargs['temperature'], 0.2)
        self.values['AZURE_RESPONSES_ENDPOINT'] = 'https://terra.example.com/openai/v1'
        with self.assertRaises(RuntimeError):
            agent.chat_model(0.2)

    def test_real_azure_responses_model_builds_tool_and_structured_output(self):
        self.values['CHAT_PROVIDER'] = 'azure_responses'
        model = agent.chat_model(0.1)
        self.assertIsNotNone(model.with_structured_output(agent.DraftResponse))
        self.assertIsNotNone(model.bind_tools([agent.DraftResponse]))

    def test_azure_responses_sends_to_azure_without_temperature(self):
        import json
        import httpx
        from langchain_openai import ChatOpenAI
        self.values['CHAT_PROVIDER'] = 'azure_responses'
        requests = []
        def handler(request):
            requests.append(request)
            return httpx.Response(200, json={'id': 'resp_test', 'object': 'response', 'created_at': 1,
                'status': 'completed', 'model': 'team-terra', 'output': [{'type': 'message', 'id': 'msg_1',
                    'status': 'completed', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'OK', 'annotations': []}]}]})
        client = httpx.Client(transport=httpx.MockTransport(handler))
        with patch.object(agent, 'ChatOpenAI', side_effect=lambda **kwargs: ChatOpenAI(http_client=client, **kwargs)):
            agent.chat_model(0.1).invoke('test')
        self.assertEqual(str(requests[0].url), 'https://terra-resource.openai.azure.com/openai/v1/responses')
        payload = json.loads(requests[0].content)
        self.assertEqual(payload['model'], 'team-terra')
        self.assertEqual(payload['reasoning']['effort'], 'medium')
        self.assertNotIn('temperature', payload)
        self.assertEqual(requests[0].headers['authorization'], 'Bearer azure-terra-key')


if __name__ == '__main__':
    unittest.main()
