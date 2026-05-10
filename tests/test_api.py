"""
Test suite for the spam classifier API and model.
Run: pytest tests/ -v
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

# Mock the model loading so tests don't require a trained model
MOCK_RESULT = {
    "label": "spam",
    "is_spam": True,
    "spam_probability": 0.95,
    "ham_probability": 0.05,
    "confidence": 0.95,
}

MOCK_HAM_RESULT = {
    "label": "ham",
    "is_spam": False,
    "spam_probability": 0.02,
    "ham_probability": 0.98,
    "confidence": 0.98,
}


@pytest.fixture
def client():
    with patch("src.model.load_model") as mock_load:
        mock_model = MagicMock()
        mock_model.predict.return_value = [1]
        mock_model.predict_proba.return_value = [[0.05, 0.95]]
        mock_load.return_value = mock_model

        with patch("src.model.predict", return_value=[MOCK_RESULT]):
            with patch("src.model.predict_single", return_value=MOCK_RESULT):
                from app import app
                yield TestClient(app)


class TestHealth:
    def test_health_endpoint(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "version" in data

    def test_root_returns_html(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]


class TestPredict:
    def test_predict_spam(self, client):
        resp = client.post("/predict", json={"text": "WIN FREE MONEY NOW CLICK HERE"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert "prediction" in data
        p = data["prediction"]
        assert p["label"] in ("spam", "ham")
        assert 0 <= p["spam_probability"] <= 1
        assert 0 <= p["confidence"] <= 1
        assert "text_preview" in data
        assert "processing_time_ms" in data

    def test_predict_empty_text_rejected(self, client):
        resp = client.post("/predict", json={"text": ""})
        assert resp.status_code == 422

    def test_predict_too_long_text_rejected(self, client):
        resp = client.post("/predict", json={"text": "a" * 10001})
        assert resp.status_code == 422

    def test_predict_whitespace_only_rejected(self, client):
        resp = client.post("/predict", json={"text": "   "})
        # Should be rejected after stripping
        assert resp.status_code in (422, 422)

    def test_text_preview_truncated(self, client):
        long_text = "spam " * 50
        resp = client.post("/predict", json={"text": long_text})
        assert resp.status_code == 200
        assert len(resp.json()["text_preview"]) <= 103  # 100 + ellipsis


class TestBatchPredict:
    def test_batch_predict(self, client):
        with patch("src.model.predict", return_value=[MOCK_RESULT, MOCK_HAM_RESULT]):
            resp = client.post("/predict/batch", json={
                "texts": ["Free prize!", "Meeting at 3pm tomorrow"]
            })
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["count"] == 2
        assert len(data["predictions"]) == 2

    def test_batch_empty_list_rejected(self, client):
        resp = client.post("/predict/batch", json={"texts": []})
        assert resp.status_code == 422

    def test_batch_too_many_rejected(self, client):
        resp = client.post("/predict/batch", json={"texts": ["text"] * 51})
        assert resp.status_code == 422


class TestExamples:
    def test_examples_endpoint(self, client):
        resp = client.get("/examples")
        assert resp.status_code == 200
        data = resp.json()
        assert "spam_examples" in data
        assert "ham_examples" in data
        assert len(data["spam_examples"]) > 0
        assert len(data["ham_examples"]) > 0


class TestProcessTimeHeader:
    def test_process_time_header_present(self, client):
        resp = client.get("/health")
        assert "x-process-time-ms" in resp.headers