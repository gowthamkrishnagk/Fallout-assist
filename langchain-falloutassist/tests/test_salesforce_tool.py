import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from falloutassist_next.salesforce import SalesforceSpecialist


class SalesforceToolTests(unittest.TestCase):
    def setUp(self):
        self.values = {'SALESFORCE_AUTH_MODE': 'token', 'SALESFORCE_CLI_ORG': 'my-org',
                       'SALESFORCE_INSTANCE_URL': 'https://example.my.salesforce.com',
                       'SALESFORCE_ACCESS_TOKEN': 'secret-token',
                       'SALESFORCE_API_VERSION': 'v64.0', 'TLS_CA_BUNDLE': ''}
        config = patch('falloutassist_next.salesforce.config_value', side_effect=self.values.__getitem__)
        config.start()
        self.addCleanup(config.stop)
        self.specialist = SalesforceSpecialist()

    def test_simple_salesforce_query_is_bounded_and_escaped(self):
        with patch('falloutassist_next.salesforce.Salesforce') as client:
            client.return_value.query.return_value = {'records': [{'Id': 'id'}]}
            self.assertEqual(self.specialist._query('Order', 'OrderNumber', "x' OR x"), [{'Id': 'id'}])
            query = client.return_value.query.call_args.args[0]
            self.assertIn("OrderNumber = 'x\\' OR x' LIMIT 20", query)
            self.assertEqual(client.call_args.kwargs['version'], '64.0')

    def test_rejects_unapproved_object_or_field(self):
        for obj, field in [('User', 'Id'), ('Order', 'Password')]:
            with self.assertRaises(ValueError):
                self.specialist._query(obj, field, 'abc')

    def test_cli_uses_org_identity_and_access_token_without_shell(self):
        self.values['SALESFORCE_AUTH_MODE'] = 'cli'
        outputs = [{'instanceUrl': 'https://example.my.salesforce.com'}, {'accessToken': 'secret-token'}]
        completed = [SimpleNamespace(returncode=0, stdout=json.dumps({'result': x})) for x in outputs]
        with patch('falloutassist_next.salesforce.shutil.which', return_value='sf'), \
             patch('falloutassist_next.salesforce.subprocess.run', side_effect=completed) as run:
            self.assertEqual(self.specialist._credentials(), ('https://example.my.salesforce.com', 'secret-token'))
            self.assertEqual(run.call_count, 2)
            self.assertNotIn('shell', run.call_args.kwargs)
            self.assertIn('show-access-token', run.call_args.args[0])

    def test_rejects_unsafe_org_and_never_exposes_cli_error(self):
        self.values.update(SALESFORCE_AUTH_MODE='cli', SALESFORCE_CLI_ORG='bad;command')
        with patch('falloutassist_next.salesforce.shutil.which', return_value='sf'), \
             patch('falloutassist_next.salesforce.subprocess.run') as run:
            with self.assertRaises(RuntimeError):
                self.specialist._credentials()
            run.assert_not_called()

    def test_older_cli_returns_token_from_org_display(self):
        self.values['SALESFORCE_AUTH_MODE'] = 'cli'
        result = {'result': {'instanceUrl': 'https://example.my.salesforce.com', 'accessToken': 'secret-token'}}
        completed = SimpleNamespace(returncode=0, stdout=json.dumps(result))
        with patch('falloutassist_next.salesforce.shutil.which', return_value='sf'), \
             patch('falloutassist_next.salesforce.subprocess.run', return_value=completed) as run:
            self.assertEqual(self.specialist._credentials(), ('https://example.my.salesforce.com', 'secret-token'))
            self.assertEqual(run.call_count, 1)

    def test_bad_instance_cannot_receive_token(self):
        self.values['SALESFORCE_INSTANCE_URL'] = 'http://example.com'
        with patch('falloutassist_next.salesforce.Salesforce') as client:
            with self.assertRaises(RuntimeError):
                self.specialist._query('Order', 'OrderNumber', '123')
            client.assert_not_called()

    def test_automatic_specialist_refuses_to_query_without_approval(self):
        with patch.object(self.specialist, '_query') as query:
            result = self.specialist.invoke({'query_text': 'Order 123'})
            self.assertEqual(result['status'], 'approval_required')
            query.assert_not_called()


if __name__ == '__main__':
    unittest.main()
