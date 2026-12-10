"""Milestone 12: web edge guardrails (no model calls; the graph is faked)."""
import pytest
from fastapi.testclient import TestClient

from counterdesk import api

FINAL = {"status": "ok", "route": "sop", "reply": "No.\nSources: SOP-05 §3", "chunks": ["secret"], "error": "x"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "limiter", api.RateLimiter())  # fresh limits for each test
    monkeypatch.setattr(api.graph, "ask", lambda q, thread_id=None: dict(FINAL))

    def fake_stream(q, thread_id=None):
        yield {"type": "step", "node": "retrieve", "label": "Searching the SOPs"}
        yield {"type": "final", "state": dict(FINAL)}

    monkeypatch.setattr(api.graph, "ask_stream", fake_stream)
    return TestClient(api.app, raise_server_exceptions=False)


def test_health_and_security_headers(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"


def test_page_is_served_and_docs_are_off(client):
    assert client.get("/").status_code == 200
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_answer_shows_only_public_fields(client):
    r = client.post("/api/ask", json={"question": "Can I sell it?"})
    assert r.status_code == 200 and r.json() == {"status": "ok", "route": "sop", "reply": FINAL["reply"]}


@pytest.mark.parametrize("body", [
    {"question": ""},
    {"question": "x" * 501},
    {"question": "ok", "session_id": "bad id with spaces"},
])
def test_bad_input_is_refused(client, body):
    assert client.post("/api/ask", json=body).status_code == 422


def test_per_minute_limit(client, monkeypatch):
    monkeypatch.setattr(api, "PER_MINUTE", 2)
    codes = [client.post("/api/ask", json={"question": "q"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_site_daily_cap(client, monkeypatch):
    monkeypatch.setattr(api, "SITE_PER_DAY", 1)
    assert client.post("/api/ask", json={"question": "q"}).status_code == 200
    r = client.post("/api/ask", json={"question": "q"}, headers={"X-Forwarded-For": "203.0.113.9"})
    assert r.status_code == 429 and "today" in r.json()["detail"]


def test_stream_sends_steps_then_final(client):
    r = client.post("/api/ask/stream", json={"question": "q"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.text.index("event: step") < r.text.index("event: final")
    assert "secret" not in r.text


def test_errors_reveal_nothing(client, monkeypatch):
    def boom(q, thread_id=None):
        raise RuntimeError("GROQ_API_KEY=abc stack details")

    monkeypatch.setattr(api.graph, "ask", boom)
    r = client.post("/api/ask", json={"question": "q"})
    assert r.status_code == 500 and r.json() == {"error": api.GENERIC_ERROR}
    assert "GROQ" not in r.text



def test_stream_error_is_generic(client, monkeypatch):
    def broken(q, thread_id=None):
        yield {"type": "step", "node": "retrieve", "label": "Searching the SOPs"}
        raise RuntimeError("internal detail")

    monkeypatch.setattr(api.graph, "ask_stream", broken)
    r = client.post("/api/ask/stream", json={"question": "q"})
    assert "event: error" in r.text and "internal detail" not in r.text