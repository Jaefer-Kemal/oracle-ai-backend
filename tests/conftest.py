import hashlib
import os
import sys

import pytest

os.environ.update({
    "ENVIRONMENT": "test",
    "DATABASE_URL": os.environ.get("TEST_DATABASE_URL", "postgresql://postgres@localhost:5433/oracle_test"),
    "ALLOWED_ORIGINS": "https://dashboard.example.com",
    "JWT_SECRET": "test-secret-" + "a" * 40,
    "JWT_REFRESH_SECRET": "test-refresh-" + "b" * 40,
    "ADMIN_USERNAME": "admin",
    "ADMIN_PASSWORD": "correct-horse-battery",
    "COHERE_API_KEY": "test",
    "GOOGLE_API_KEY": "test",
    "QUERY_LIMIT_PER_MINUTE": "3",
    "LOGIN_LIMIT_PER_MINUTE": "5",
})
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def fake_vector(text: str):
    """Deterministic 1536-dim vector: shared words give similar vectors."""
    vec = [0.0] * 1536
    for word in text.lower().split():
        word = "".join(ch for ch in word if ch.isalnum())
        if len(word) < 3:
            continue
        idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % 1536
        vec[idx] += 1.0
    if not any(vec):
        vec[0] = 1.0
    return vec


class FakeCohere:
    def embed(self, texts, input_type="search_document"):
        return [fake_vector(t) for t in texts]

    def rerank(self, query, documents, top_n):
        return None


class FakeLLM:
    configured = True
    calls = []

    def generate(self, prompt, *, max_tokens=700, temperature=0.3):
        FakeLLM.calls.append(prompt)
        if "SEARCH QUERY:" in prompt:
            return "delivery time"
        if "CATEGORY:" in prompt:
            return "Delivery"
        return "Delivery takes one to two days.\nFOLLOW-UPS:\n- Is delivery free?\n- Can I pick up?"


@pytest.fixture(scope="session")
def app_client():
    from fastapi.testclient import TestClient
    import main
    from models import Base, engine
    from sqlalchemy import text
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(bind=engine)
    with TestClient(main.app) as client:
        main.cohere_service = FakeCohere()
        from services import AIService
        main.ai_service = AIService(llm=FakeLLM())
        yield client


@pytest.fixture(autouse=True)
def reset_limits():
    from ratelimit import limiter
    limiter.reset()
    yield
    limiter.reset()


@pytest.fixture
def admin_headers(app_client):
    r = app_client.post("/auth/login", json={"username": "admin", "password": "correct-horse-battery"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture
def demo_headers(app_client):
    r = app_client.post("/auth/demo")
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}
