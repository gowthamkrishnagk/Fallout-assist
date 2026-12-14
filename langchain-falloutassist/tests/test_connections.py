"""Connection URL rules: secrets travel over HTTPS, except to a Langfuse on this same host."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from falloutassist_next import storage


class LangfuseUrlTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        original, path = storage.connect, Path(temporary.name) / "connections.sqlite3"
        for target in (patch.object(storage, "database_backend", return_value="sqlite"),
                       patch.object(storage, "connect", side_effect=lambda: original(path)),
                       patch.dict(os.environ, {"SESSION_SECRET": "isolated-connections-test-secret"})):
            target.start()
            self.addCleanup(target.stop)
        storage.initialize()

    def test_loopback_http_is_allowed(self):
        for url in ("http://127.0.0.1:3000", "http://localhost:3000", "https://langfuse.example.com"):
            with self.subTest(url=url):
                saved = storage.update_connection_config({"LANGFUSE_BASE_URL": url}, "tester")
                self.assertEqual(saved["values"]["LANGFUSE_BASE_URL"], url)

    def test_http_over_the_network_is_refused(self):
        for url in ("http://192.0.2.10:3000", "http://langfuse.example.com",
                    "http://user:pass@127.0.0.1:3000", "ftp://127.0.0.1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                storage.update_connection_config({"LANGFUSE_BASE_URL": url}, "tester")


if __name__ == "__main__":
    unittest.main()
