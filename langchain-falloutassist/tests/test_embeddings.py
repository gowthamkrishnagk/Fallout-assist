"""EMBEDDING_MODEL: "azure:<deployment>" uses Azure OpenAI; other values are HuggingFace models."""

import unittest
from unittest.mock import patch

from falloutassist_next import history

CONFIG = {"EMBEDDING_MODEL": "azure:text-embedding-ada-002", "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com",
          "AZURE_OPENAI_API_KEY": "test-key", "AZURE_OPENAI_API_VERSION": "2024-10-21"}


class EmbeddingModelTests(unittest.TestCase):
    def setUp(self):
        history._embedding_client.cache_clear()
        self.addCleanup(history._embedding_client.cache_clear)
        patcher = patch.object(history, "config_value", side_effect=lambda key: CONFIG.get(key, ""))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_azure_prefix_builds_an_azure_client_from_the_ai_connection(self):
        with patch.object(history, "AzureOpenAIEmbeddings") as azure, \
                patch.object(history, "HuggingFaceEmbeddings") as hugging_face:
            history._embeddings_for_model("azure:text-embedding-ada-002")
        hugging_face.assert_not_called()
        kwargs = azure.call_args.kwargs
        self.assertEqual((kwargs["azure_deployment"], kwargs["azure_endpoint"], kwargs["api_key"]),
                         ("text-embedding-ada-002", "https://example.openai.azure.com", "test-key"))

    def test_azure_needs_the_ai_connection(self):
        CONFIG_WITHOUT_KEY = {**CONFIG, "AZURE_OPENAI_API_KEY": ""}
        with patch.object(history, "config_value", side_effect=lambda key: CONFIG_WITHOUT_KEY.get(key, "")):
            with self.assertRaises(RuntimeError):
                history._embeddings_for_model("azure:text-embedding-ada-002")

    def test_azure_window_uses_tiktoken_and_the_8191_token_limit(self):
        with patch.object(history, "TiktokenOffsets") as offsets:
            window = history._embedding_window()
        offsets.assert_called_once_with("text-embedding-ada-002")
        self.assertEqual(window.limit, 8191)

    def test_other_names_stay_huggingface(self):
        with patch.object(history, "AzureOpenAIEmbeddings") as azure, \
                patch.object(history, "HuggingFaceEmbeddings") as hugging_face:
            history._embeddings_for_model("sentence-transformers/all-MiniLM-L6-v2")
        azure.assert_not_called()
        hugging_face.assert_called_once_with(model_name="sentence-transformers/all-MiniLM-L6-v2")


if __name__ == "__main__":
    unittest.main()
