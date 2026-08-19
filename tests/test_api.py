"""Tests for api/app.py — uses FastAPI's TestClient (no server needed to run
these; they call the app in-process). Requires models/*.joblib to already
exist — run `python src/train_baseline.py` first if these fail with a
FileNotFoundError."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_categories_returns_nonempty_list():
    resp = client.get("/categories")
    assert resp.status_code == 200
    cats = resp.json()["categories"]
    assert isinstance(cats, list) and len(cats) > 0


def test_model_info():
    resp = client.get("/model-info")
    assert resp.status_code == 200
    assert "model_name" in resp.json()


def test_predict_valid_question():
    resp = client.post("/predict", json={"question": "ما أسباب تساقط الشعر؟"})
    assert resp.status_code == 200
    body = resp.json()
    assert "prediction" in body
    assert "confidence" in body
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["top_predictions"]) <= 3
    assert "disclaimer" in body


def test_predict_empty_question_rejected():
    resp = client.post("/predict", json={"question": ""})
    assert resp.status_code == 422  # pydantic min_length=1 validation


def test_predict_missing_field_rejected():
    resp = client.post("/predict", json={})
    assert resp.status_code == 422


def test_predict_very_long_question():
    long_q = "ما سبب الصداع؟ " * 200  # well over reasonable length
    resp = client.post("/predict", json={"question": long_q[:2000]})
    assert resp.status_code == 200


def test_predict_non_arabic_input_does_not_crash():
    resp = client.post("/predict", json={"question": "why do I have a headache?"})
    assert resp.status_code == 200


def test_similar_returns_results_list():
    resp = client.post("/similar", json={"question": "ما علاج حب الشباب؟", "k": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert "results" in body
    assert len(body["results"]) <= 2


def test_similar_default_k():
    resp = client.post("/similar", json={"question": "ما أسباب الصداع؟"})
    assert resp.status_code == 200
