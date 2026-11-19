"""Smoke tests for FastAPI scheduler endpoints skeleton."""

from fastapi.testclient import TestClient

from zerocloud.scheduler.api import app

client = TestClient(app)


def test_ingest_endpoint_returns_501():
    response = client.post(
        "/ingest",
        json={"doc_id": "doc_001", "file_path": "data/s0_corpus/s0_test_10pp.pdf"},
    )
    assert response.status_code == 501
    assert "not yet implemented" in response.json()["detail"].lower()


def test_query_endpoint_returns_501():
    response = client.post(
        "/query",
        json={"query": "বাংলাদেশের রাজধানী কী?", "doc_ids": ["doc_001"]},
    )
    assert response.status_code == 501
    assert "not yet implemented" in response.json()["detail"].lower()


def test_status_endpoint_returns_501():
    response = client.get("/status")
    assert response.status_code == 501
    assert "not yet implemented" in response.json()["detail"].lower()


def test_policy_switch_endpoint_returns_501():
    response = client.post("/policy", json={"policy": "P2"})
    assert response.status_code == 501
    assert "not yet implemented" in response.json()["detail"].lower()


def test_policy_state_endpoint_returns_501():
    response = client.get("/policy/state")
    assert response.status_code == 501
    assert "not yet implemented" in response.json()["detail"].lower()
