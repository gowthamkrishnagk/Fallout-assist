"""Session cookie security remains independent of retired OAuth endpoints."""
import os
import unittest
from unittest.mock import patch
from falloutassist_next import web


class SessionHttpsTests(unittest.TestCase):
    def test_public_https_origin_enables_secure_cookie(self):
        with patch.dict(os.environ, {"APP_PUBLIC_BASE_URL": "https://falloutassist.example", "SESSION_COOKIE_SECURE": ""}, clear=True):
            self.assertTrue(web._secure_session_cookie())

    def test_legacy_origin_preserves_cookie_security_during_upgrade(self):
        with patch.dict(os.environ, {"ROVO_PUBLIC_BASE_URL": "https://falloutassist.example", "SESSION_COOKIE_SECURE": ""}, clear=True):
            self.assertTrue(web._secure_session_cookie())

    def test_local_cookie_override_and_explicit_secure_setting(self):
        for value, expected in (("false", False), ("true", True)):
            with patch.dict(os.environ, {"SESSION_COOKIE_SECURE": value}, clear=True):
                self.assertEqual(web._secure_session_cookie(), expected)


if __name__ == "__main__":
    unittest.main()
