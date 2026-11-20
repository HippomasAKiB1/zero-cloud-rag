"""Unit and integration tests for FastAPI scheduler and RAG endpoints."""

from fastapi.testclient import TestClient

from zerocloud.scheduler.api import app, pipeline

# Set pipeline to mock mode for deterministic, fast API test execution
pipeline.mock_mode = True
client = TestClient(app)


def test_api_status_telemetry():
    response = client.get("/status")
    assert response.status_code == 200
    data = response.json()
    assert "hardware" in data
    assert "models" in data
    assert "pipeline" in data
    assert data["hardware"]["total_vram_mb"] == 4096.0
    assert "physical_gpu_name" in data["hardware"] or "nvml_error" in data["hardware"]
    assert "indexed_documents_count" in data["pipeline"]


def test_api_policy_switching():
    # Test valid switch to P5
    resp = client.post("/policy", json={"policy": "P5"})
    assert resp.status_code == 200
    assert resp.json()["active_policy"] == "P5"
    assert pipeline.active_policy == "P5"

    # Test valid switch to P0
    resp = client.post("/policy", json={"policy": "P0"})
    assert resp.status_code == 200
    assert resp.json()["active_policy"] == "P0"
    assert pipeline.active_policy == "P0"

    # Test invalid switch
    bad_resp = client.post("/policy", json={"policy": "P_INVALID"})
    assert bad_resp.status_code == 400


def test_api_policy_state():
    resp = client.get("/policy/state")
    assert resp.status_code == 200
    data = resp.json()
    assert "classifier" in data
    assert "telemetry" in data
    assert "table_score_threshold" in data["classifier"]


def test_api_ingest_missing_file():
    resp = client.post("/ingest", json={"doc_id": "nonexistent", "file_path": "does_not_exist.pdf"})
    assert resp.status_code == 404


def test_api_ingest_and_query_flow(tmp_path):
    # Ingest a real sample file
    doc_path = tmp_path / "bafco_form_1918.txt"
    doc_path.write_text(
        "বাংলাদেশ সরকারের ফরম ১৯১৮: পদবি: গবেষণা সহকারী, বেতন স্কেল: ২২০০০-৫৩০০০ টাকা।",
        encoding="utf-8",
    )

    ingest_resp = client.post(
        "/ingest",
        json={
            "doc_id": "bafco_1918",
            "file_path": str(doc_path),
            "policy": "P5",
        },
    )
    assert ingest_resp.status_code == 200
    ingest_data = ingest_resp.json()
    assert ingest_data["status"] == "success"
    assert ingest_data["doc_id"] == "bafco_1918"
    assert ingest_data["routed_device"] in ["CPU", "GPU"]
    assert ingest_data["result"]["char_count"] > 0

    # Query the ingested document
    query_resp = client.post(
        "/query",
        json={
            "query": "গবেষণা সহকারী পদের বেতন স্কেল কত?",
            "doc_ids": ["bafco_1918"],
            "policy": "P5",
            "top_k": 1,
        },
    )
    assert query_resp.status_code == 200
    query_data = query_resp.json()
    assert query_data["status"] == "success"
    assert query_data["policy"] == "P5"
    assert "answer" in query_data
    assert query_data["verification_state"] in ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
    assert "badge" in query_data
    assert "metrics" in query_data
    assert query_data["metrics"]["tau_refuse"] == 0.58
