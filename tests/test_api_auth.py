"""M5.3: sign-in, roles, API keys, audit, budget, through the HTTP API, across two workspaces.

Needs the local Postgres (docker compose up -d db); skipped if it is not running. Creates two
temporary workspaces with an admin each and removes everything at the end. $0: no Claude call.
"""

import os
import secrets
import uuid

import jwt
import psycopg
import pytest

os.environ.setdefault("FINRAG_JWT_SECRET", secrets.token_urlsafe(48))

from fastapi.testclient import TestClient  # noqa: E402

from finrag import auth  # noqa: E402
from finrag.db import connect  # noqa: E402
from finrag.workspaces import create_workspace  # noqa: E402

PASSWORD = "correct horse battery"


@pytest.fixture(scope="module")
def env():
    try:
        owner = connect(autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("local Postgres is not running")
    from finrag.api import app
    tag = uuid.uuid4().hex[:8]
    spaces = {}
    try:   # clean up even when the setup itself fails half-way
        for name in ("A", "B"):
            email = f"admin-{name.lower()}-{tag}@test.example"
            ws, user = create_workspace(owner, f"test {name} {tag}", email, PASSWORD, daily_budget_usd=0.5)
            spaces[name] = {"ws": ws, "admin_id": user, "admin": email}
        with TestClient(app) as client:
            yield client, spaces, tag
    finally:
        for s in spaces.values():
            owner.execute("DELETE FROM audit_log WHERE workspace_id = %s", (s["ws"],))
            owner.execute("DELETE FROM workspaces WHERE id = %s", (s["ws"],))   # cascades to users, keys
        owner.close()


def login(client, email, password=PASSWORD):
    return client.post("/auth/login", data={"username": email, "password": password})


def bearer(client, email, password=PASSWORD):
    r = login(client, email, password)
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_login_and_me(env):
    client, spaces, tag = env
    h = bearer(client, spaces["A"]["admin"])
    me = client.get("/auth/me", headers=h).json()
    assert me["role"] == "admin" and me["workspace"]["name"] == f"test A {tag}"
    assert client.get("/auth/me").status_code == 401


def test_wrong_password_and_unknown_email_look_the_same(env):
    client, spaces, _ = env
    wrong = login(client, spaces["A"]["admin"], "not the password!")
    unknown = login(client, "nobody@test.example", "not the password!")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_roles(env):
    client, spaces, tag = env
    h = bearer(client, spaces["A"]["admin"])
    for role in ("member", "viewer"):
        r = client.post("/users", headers=h, json={"email": f"{role}-{tag}@test.example", "password": PASSWORD,
                                                   "role": role})
        assert r.status_code == 201, r.text
    for role in ("member", "viewer"):
        hr = bearer(client, f"{role}-{tag}@test.example")
        assert client.get("/auth/me", headers=hr).status_code == 200
        assert client.get("/users", headers=hr).status_code == 403
        assert client.post("/api-keys", headers=hr, json={"name": "x"}).status_code == 403
    assert client.post("/users", headers=h, json={"email": f"short-{tag}@test.example",
                                                  "password": "short"}).status_code == 422


def test_email_is_unique_across_workspaces(env):
    client, spaces, _ = env
    h = bearer(client, spaces["A"]["admin"])
    r = client.post("/users", headers=h, json={"email": spaces["B"]["admin"].upper(), "password": PASSWORD})
    assert r.status_code == 409


def test_lockout_after_five_wrong_passwords_and_admin_reset(env):
    client, spaces, tag = env
    h = bearer(client, spaces["A"]["admin"])
    email = f"locked-{tag}@test.example"
    user_id = client.post("/users", headers=h, json={"email": email, "password": PASSWORD}).json()["id"]
    for _ in range(auth.MAX_FAILED_LOGINS):
        assert login(client, email, "wrong password!!").status_code == 401
    assert login(client, email).status_code == 401              # right password, but locked
    r = client.patch(f"/users/{user_id}", headers=h, json={"password": PASSWORD + " 2"})
    assert r.status_code == 200 and r.json()["locked_until"] is None
    assert login(client, email, PASSWORD + " 2").status_code == 200
    actions = [a["action"] for a in client.get("/audit", headers=h).json()]
    assert "login_failed" in actions and "user_updated" in actions


def test_disabled_user_is_out_at_once(env):
    client, spaces, tag = env
    h = bearer(client, spaces["A"]["admin"])
    email = f"leaver-{tag}@test.example"
    user_id = client.post("/users", headers=h, json={"email": email, "password": PASSWORD}).json()["id"]
    hl = bearer(client, email)
    assert client.patch(f"/users/{user_id}", headers=h, json={"active": False}).status_code == 200
    assert client.get("/auth/me", headers=hl).status_code == 401   # the token is still valid, the user is not


def test_api_key_works_until_revoked(env):
    client, spaces, _ = env
    h = bearer(client, spaces["A"]["admin"])
    created = client.post("/api-keys", headers=h, json={"name": "n8n", "role": "viewer"}).json()
    hk = {"X-API-Key": created["key"]}
    me = client.get("/auth/me", headers=hk).json()
    assert me["kind"] == "api_key" and me["role"] == "viewer"
    listed = client.get("/api-keys", headers=h).json()
    assert all("key" not in k and "key_hash" not in k for k in listed)
    assert client.delete(f"/api-keys/{created['id']}", headers=h).status_code == 200
    assert client.get("/auth/me", headers=hk).status_code == 401


def test_admin_of_a_cannot_touch_b(env):
    client, spaces, _ = env
    ha, hb = bearer(client, spaces["A"]["admin"]), bearer(client, spaces["B"]["admin"])
    b_key = client.post("/api-keys", headers=hb, json={"name": "b-key"}).json()["id"]
    assert client.patch(f"/users/{spaces['B']['admin_id']}", headers=ha, json={"active": False}).status_code == 404
    assert client.delete(f"/api-keys/{b_key}", headers=ha).status_code == 404
    emails = {u["email"] for u in client.get("/users", headers=ha).json()}
    assert spaces["B"]["admin"] not in emails
    assert all(a["actor"] != spaces["B"]["admin"] for a in client.get("/audit", headers=ha).json())
    assert client.get("/auth/me", headers=hb).status_code == 200   # B's admin is still active


def test_token_pointing_at_another_workspace_is_rejected(env):
    client, spaces, _ = env
    forged = jwt.encode({"sub": spaces["A"]["admin_id"], "ws": spaces["B"]["ws"], "exp": 4102444800},
                        auth.jwt_secret(), algorithm="HS256")
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401
    garbage = jwt.encode({"sub": "x", "ws": "not-a-uuid", "exp": 4102444800}, auth.jwt_secret(), algorithm="HS256")
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {garbage}"}).status_code == 401


def test_usage_shows_the_workspace_budget(env):
    client, spaces, _ = env
    r = client.get("/usage", headers=bearer(client, spaces["A"]["admin"])).json()
    assert r == {"spent_today_usd": 0.0, "daily_budget_usd": 0.5}


def test_change_own_password(env):
    client, spaces, tag = env
    h = bearer(client, spaces["A"]["admin"])
    email = f"changer-{tag}@test.example"
    client.post("/users", headers=h, json={"email": email, "password": PASSWORD})
    hc = bearer(client, email)
    bad = client.post("/auth/password", headers=hc, json={"current_password": "wrong one!!!!", "new_password": PASSWORD + "x"})
    assert bad.status_code == 401
    ok = client.post("/auth/password", headers=hc, json={"current_password": PASSWORD, "new_password": PASSWORD + "x"})
    assert ok.status_code == 200
    assert login(client, email).status_code == 401
    assert login(client, email, PASSWORD + "x").status_code == 200
