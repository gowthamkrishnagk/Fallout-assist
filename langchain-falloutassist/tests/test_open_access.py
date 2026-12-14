"""Dashboard sign-in: easy passwords are accepted, but every API call needs a signed-in user."""

import os
from pathlib import Path
import unittest
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

from falloutassist_next import storage
from auth_helper import sign_in


class DashboardAuthTests(unittest.TestCase):
    def setUp(self):
        original = storage.connect
        path = Path.cwd() / f".auth-{uuid.uuid4().hex}.sqlite3"

        def cleanup_database():
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(str(path) + suffix)
                if candidate.exists():
                    candidate.unlink()

        self.addCleanup(cleanup_database)
        for item in (
            patch.object(storage, "database_backend", return_value="sqlite"),
            patch.object(storage, "connect", side_effect=lambda: original(path)),
            patch.dict(os.environ, {"SESSION_SECRET": "isolated-auth-test-secret"}),
        ):
            item.start()
            self.addCleanup(item.stop)
        storage.initialize()
        from falloutassist_next import web
        self.client = TestClient(web.app, base_url="http://192.0.2.50:8012")
        self.addCleanup(self.client.close)

    def test_api_needs_sign_in_and_first_visit_creates_the_admin(self):
        session = self.client.get("/api/session").json()
        self.assertTrue(session["needs_setup"])
        self.assertIsNone(session["user"])
        self.assertEqual(session["password_rules"]["min"], 4)
        for path in ("/api/dashboard", "/api/settings", "/api/ops/overview", "/api/investigations"):
            self.assertEqual(self.client.get(path).status_code, 401, path)
        self.assertEqual(self.client.get("/").status_code, 200)
        headers = sign_in(self.client, "ops", "1234")
        self.assertEqual(self.client.get("/api/dashboard").status_code, 200)
        self.assertEqual(self.client.get("/api/session").json()["user"]["role"], "admin")
        again = self.client.post("/api/auth/setup", json={"username": "x", "password": "abcd"}, headers=headers)
        self.assertEqual(again.status_code, 409)

    def test_very_easy_passwords_are_accepted_but_not_shorter_than_four(self):
        headers = sign_in(self.client)
        for password in ("1234", "aaaa", "pass"):
            response = self.client.post("/api/users", json={"username": f"u{password}", "password": password,
                                                            "role": "viewer"}, headers=headers)
            self.assertEqual(response.status_code, 201, response.text)
        short = self.client.post("/api/users", json={"username": "short", "password": "123"}, headers=headers)
        self.assertEqual(short.status_code, 400)
        self.assertNotIn("password_hash", str(self.client.get("/api/users").json()))

    def test_viewer_can_read_but_cannot_change_anything(self):
        sign_in(self.client)
        self.client.post("/api/auth/logout", headers={"x-csrf-token": self.client.get("/api/session").json()["csrf"]})
        headers = sign_in(self.client, "watcher", "1111", role="viewer")
        self.assertEqual(self.client.get("/api/settings").status_code, 200)
        self.assertEqual(self.client.get("/api/ops/overview").status_code, 200)
        self.assertEqual(self.client.put("/api/settings", json={"retrieval_top_k": 5}, headers=headers).status_code, 403)
        self.assertEqual(self.client.get("/api/connections").status_code, 403)
        self.assertEqual(self.client.get("/api/users").status_code, 403)
        self.assertEqual(self.client.post("/api/scan", headers=headers).status_code, 403)

    def test_wrong_passwords_lock_the_account(self):
        sign_in(self.client, "ops", "1234")
        csrf = self.client.post("/api/auth/logout", headers={
            "x-csrf-token": self.client.get("/api/session").json()["csrf"]}).json()["csrf"]
        for _ in range(storage.LOCKOUT_ATTEMPTS - 1):
            bad = self.client.post("/api/auth/login", json={"username": "ops", "password": "nope"},
                                   headers={"x-csrf-token": csrf})
            self.assertEqual(bad.status_code, 401)
        locked = self.client.post("/api/auth/login", json={"username": "ops", "password": "nope"},
                                  headers={"x-csrf-token": csrf})
        self.assertEqual(locked.status_code, 429)
        still = self.client.post("/api/auth/login", json={"username": "ops", "password": "1234"},
                                 headers={"x-csrf-token": csrf})
        self.assertEqual(still.status_code, 429)

    def test_csrf_still_applies_and_last_admin_is_protected(self):
        headers = sign_in(self.client)
        self.assertEqual(self.client.put("/api/settings", json={"retrieval_top_k": 5}).status_code, 403)
        me = self.client.get("/api/session").json()["user"]
        self.assertEqual(self.client.put(f"/api/users/{me['id']}", json={"role": "viewer"},
                                         headers=headers).status_code, 400)
        self.assertEqual(self.client.delete(f"/api/users/{me['id']}", headers=headers).status_code, 400)
        change = self.client.post("/api/auth/password", json={"current_password": "1234", "new_password": "abcd"},
                                  headers=headers)
        self.assertEqual(change.status_code, 200)
        self.assertEqual(storage.authenticate("admin", "abcd")[1], "")

    def test_downstream_agent_key_still_required_for_knowledge_jobs(self):
        from falloutassist_next import web
        headers = sign_in(self.client)
        with patch.object(web, "config_value", return_value=""):
            self.assertEqual(self.client.post("/api/agent-chat", json={}).status_code, 403)  # no CSRF token
            self.assertEqual(self.client.post("/api/knowledge/jobs", json={}).status_code, 401)


if __name__ == "__main__":
    unittest.main()
