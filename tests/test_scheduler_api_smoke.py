"""Smoke tests for FastAPI scheduler endpoints."""

from fastapi.testclient import TestClient

from zerocloud.scheduler.api import app

client = TestClient(app)


def test_status_endpoint_returns_200():
    response = client.get("/status")
    assert response.status_code == 200
    data = response.json()
    assert "active_policy" in data
    assert "hardware" in data
    assert "models" in data
    assert data["hardware"]["total_vram_mb"] == 4096.0


def test_policy_switch_endpoint():
    response = client.post("/policy", json={"policy": "P5"})
    assert response.status_code == 200
    assert response.json()["active_policy"] == "P5"

    # Bad policy returns 400
    bad_resp = client.post("/policy", json={"policy": "P99"})
    assert bad_resp.status_code == 400


def test_policy_state_endpoint():
    response = client.get("/policy/state")
    assert response.status_code == 200
    data = response.json()
    assert "classifier" in data
    assert "telemetry" in data


def test_ingest_endpoint_valid_and_missing_file():
    # Missing file -> 404
    missing_resp = client.post(
        "/ingest",
        json={
            "doc_id": "missing",
            "file_path": "non_existent.pdf",
        },
    )
    assert missing_resp.status_code == 404

    # Valid file -> 200
    valid_resp = client.post(
        "/ingest",
        json={
            "doc_id": "doc_001",
            "file_path": "data/s0_corpus/s0_mixed_page2.pdf",
            "policy": "P0",
        },
    )
    assert valid_resp.status_code == 200
    data = valid_resp.json()
    assert data["status"] == "success"
    assert data["policy"] == "P0"
    assert data["routed_device"] == "CPU"


def test_query_endpoint():
    response = client.post(
        "/query",
        json={
            "query": "বাংলাদেশের রাজধানী কী?",
            "doc_ids": ["doc_001"],
            "policy": "P0",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["policy"] == "P0"
    assert "answer" in data
