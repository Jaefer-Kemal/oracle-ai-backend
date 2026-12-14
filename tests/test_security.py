import io
import uuid

import config
from models import ChatSession, SessionLocal


def test_health(app_client):
    assert app_client.get("/health").json() == {"status": "ok"}


def test_cors_only_allows_listed_origins(app_client):
    good = app_client.options("/auth/login", headers={"Origin": "https://dashboard.example.com",
                                                     "Access-Control-Request-Method": "POST"})
    bad = app_client.options("/auth/login", headers={"Origin": "https://evil.example.net",
                                                    "Access-Control-Request-Method": "POST"})
    assert good.headers.get("access-control-allow-origin") == "https://dashboard.example.com"
    assert "access-control-allow-origin" not in bad.headers


def test_login_rejects_wrong_password_and_limits_attempts(app_client):
    codes = [app_client.post("/auth/login", json={"username": "admin", "password": "nope"}).status_code
             for _ in range(7)]
    assert codes[0] == 401
    assert 429 in codes


def test_refresh_cookie_is_http_only(app_client):
    r = app_client.post("/auth/login", json={"username": "admin", "password": "correct-horse-battery"})
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "path=/auth" in cookie


def test_admin_endpoints_need_sign_in(app_client):
    for method, path in [("get", "/admin/documents"), ("get", "/sessions"), ("post", "/admin/config")]:
        assert getattr(app_client, method)(path).status_code == 401


def test_demo_is_read_only(app_client, demo_headers):
    assert app_client.get("/admin/documents", headers=demo_headers).status_code == 200
    assert app_client.get("/admin/dashboard", headers=demo_headers).status_code == 200
    assert app_client.get("/admin/config", headers=demo_headers).status_code == 200
    assert app_client.post("/admin/config", json={"greeting_message": "hacked"}, headers=demo_headers).status_code == 403
    assert app_client.delete("/documents/1", headers=demo_headers).status_code == 403
    assert app_client.post("/ingest/manual", headers=demo_headers,
                           json={"title": "x", "question": "q", "answer": "a"}).status_code == 403
    assert app_client.post("/ingest", headers=demo_headers,
                           files={"file": ("a.txt", b"hello world text", "text/plain")}).status_code == 403
    assert app_client.post("/auth/change-password", headers=demo_headers,
                           json={"current_password": "x", "new_password": "y" * 12}).status_code == 403


def test_demo_only_sees_sample_conversations(app_client, demo_headers):
    db = SessionLocal()
    private_id, sample_id = str(uuid.uuid4()), str(uuid.uuid4())
    db.add(ChatSession(id=private_id, title="Real visitor chat"))
    db.add(ChatSession(id=sample_id, title="Sample chat", is_demo=True))
    db.commit()
    db.close()
    ids = [s["id"] for s in app_client.get("/sessions", headers=demo_headers).json()["items"]]
    assert sample_id in ids and private_id not in ids
    assert app_client.get(f"/sessions/{private_id}", headers=demo_headers).status_code == 404


def test_upload_rejects_wrong_type_and_large_files(app_client, admin_headers, monkeypatch):
    r = app_client.post("/ingest", headers=admin_headers, files={"file": ("x.exe", b"MZ....", "application/octet-stream")})
    assert r.status_code == 415
    monkeypatch.setattr(config, "UPLOAD_MAX_MB", 1)
    big = io.BytesIO(b"a" * (1024 * 1024 + 10))
    r = app_client.post("/ingest", headers=admin_headers, files={"file": ("big.txt", big, "text/plain")})
    assert r.status_code == 413


def test_errors_do_not_leak_details(app_client, admin_headers, monkeypatch):
    import main
    monkeypatch.setattr(main.parser_service, "file_hash", lambda content: (_ for _ in ()).throw(ValueError("secret path /etc")))
    from fastapi.testclient import TestClient
    client = TestClient(main.app, raise_server_exceptions=False)
    r = client.post("/ingest", headers=admin_headers, files={"file": ("a.txt", b"some text here ok", "text/plain")})
    assert r.status_code == 500 and "secret" not in r.text
