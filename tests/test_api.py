"""Tests for FastAPI endpoints."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from fastapi.testclient import TestClient

from api.server import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"


def test_predict_and_learn(client):
    features = [0.0] * 30
    resp = client.post("/predict-and-learn", json={"features": features, "label": 0})
    assert resp.status_code == 200
    data = resp.json()
    assert "prediction" in data
    assert "probability" in data
    assert "drift_detected" in data
    assert "model_version" in data


def test_predict_only(client):
    features = [0.0] * 30
    resp = client.post("/predict", json={"features": features})
    assert resp.status_code == 200
    data = resp.json()
    assert "prediction" in data
    assert "probability" in data


def test_predict_wrong_features(client):
    features = [0.0] * 10  # wrong size
    resp = client.post("/predict", json={"features": features})
    assert resp.status_code == 400


def test_metrics(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert "history" in data
    assert "rolling" in data


def test_model_info(client):
    resp = client.get("/model/info")
    assert resp.status_code == 200
    data = resp.json()
    assert "continual_model" in data
    assert "checkpoints" in data


def test_predict_and_learn_invalid_label(client):
    features = [0.0] * 30
    resp = client.post("/predict-and-learn", json={"features": features, "label": 5})
    assert resp.status_code == 400
