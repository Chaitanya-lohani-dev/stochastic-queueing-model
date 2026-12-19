import json
from pathlib import Path

import pytest

from app import server


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "store", server.TelemetryStore(str(tmp_path / "telemetry.db")))
    return server.app.test_client()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json["status"] == "ok"


def test_dashboard_and_live_data(client):
    client.post("/telemetry", json={"source": "k6-simulator", "event_type": "arrival_rate", "value": 6.0})
    page = client.get("/dashboard")
    assert page.status_code == 200
    assert b"CTMC Live Model" in page.data
    live = client.get("/api/live?k=3&mu=4&points=11")
    assert live.status_code == 200
    assert live.json["model"]["parameters"]["lambda_1"] == 6.0
    assert len(live.json["model"]["state_series"]) == 8


def test_ingest_and_list_telemetry(client):
    response = client.post("/telemetry", json={"source": "ctmc-1", "event_type": "queue_length", "value": 3, "metadata": {"phase": 0}})
    assert response.status_code == 201
    listed = client.get("/telemetry?limit=10")
    assert listed.status_code == 200
    assert listed.json["items"][0]["value"] == 3.0


def test_solve_ctmc(client):
    response = client.post("/ctmc/solve", json={"k": 3, "points": 11})
    assert response.status_code == 200
    assert response.json["states"] == 8
    assert response.json["probability_conservation_error"] < 1e-8


def test_solve_ctmc_from_latest_telemetry(client):
    client.post("/telemetry", json={"source": "k6-simulator", "event_type": "arrival_rate", "value": 7.5})
    response = client.post("/ctmc/solve-from-telemetry", json={"source": "k6-simulator", "k": 3, "points": 11})
    assert response.status_code == 200
    assert response.json["parameters"]["lambda_1"] == 7.5
    assert response.json["probability_conservation_error"] < 1e-8


def test_metrics_endpoint(client):
    client.post("/telemetry", json={"source": "test", "event_type": "load", "value": 0.5})
    response = client.get("/metrics")
    assert response.status_code == 200
    assert b"ctmc_telemetry_events_total" in response.data
