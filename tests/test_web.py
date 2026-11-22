"""The web page and JSON API."""

from fastapi.testclient import TestClient

from pickwick_triage.web import app

client = TestClient(app)


def test_page_loads():
    r = client.get("/")
    assert r.status_code == 200
    assert "Emergency triage" in r.text


def test_health_reports_mode():
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["mode"] in ("full", "light")


def test_classify_returns_a_verdict():
    body = client.post("/api/classify", json={"text": "Huele a gas en la cocina"}).json()
    assert body["tier"] == "EMERGENCY"
    assert body["hazard"] == "gas"


def test_empty_and_oversized_text_are_rejected():
    assert client.post("/api/classify", json={"text": ""}).status_code == 422
    assert client.post("/api/classify", json={"text": "x" * 501}).status_code == 422
