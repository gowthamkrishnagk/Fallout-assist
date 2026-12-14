"""Sign a TestClient in as a dashboard user; returns the CSRF header for writes."""

from falloutassist_next import storage


def sign_in(client, username="admin", password="1234", role="admin") -> dict:
    csrf = client.get("/api/session").json()["csrf"]
    if storage.user_count() == 0 and role == "admin":
        response = client.post("/api/auth/setup", json={"username": username, "password": password},
                               headers={"x-csrf-token": csrf})
    else:
        if not any(user["username"] == username for user in storage.list_users()):
            storage.create_user(username, password, role, "test")
        response = client.post("/api/auth/login", json={"username": username, "password": password},
                               headers={"x-csrf-token": csrf})
    assert response.status_code == 200, response.text
    return {"x-csrf-token": response.json()["csrf"]}
