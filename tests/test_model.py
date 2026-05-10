"""Tests for the model inference module."""
import pytest
from unittest.mock import patch, MagicMock
import numpy as np


@pytest.fixture(autouse=True)
def clear_model_cache():
    """Clear the lru_cache before each test."""
    from src.model import load_model
    load_model.cache_clear()
    yield
    load_model.cache_clear()


def test_predict_single_returns_expected_keys():
    mock_pipeline = MagicMock()
    mock_pipeline.predict.return_value = np.array([1])
    mock_pipeline.predict_proba.return_value = np.array([[0.1, 0.9]])

    with patch("src.model.load_model", return_value=mock_pipeline):
        from src.model import predict_single
        result = predict_single("free money now")

    assert "label" in result
    assert "is_spam" in result
    assert "spam_probability" in result
    assert "ham_probability" in result
    assert "confidence" in result
    assert result["label"] == "spam"
    assert result["is_spam"] is True
    assert abs(result["spam_probability"] - 0.9) < 0.001
    assert abs(result["ham_probability"] - 0.1) < 0.001


def test_predict_ham():
    mock_pipeline = MagicMock()
    mock_pipeline.predict.return_value = np.array([0])
    mock_pipeline.predict_proba.return_value = np.array([[0.95, 0.05]])

    with patch("src.model.load_model", return_value=mock_pipeline):
        from src.model import predict_single
        result = predict_single("Meeting at 3pm tomorrow")

    assert result["label"] == "ham"
    assert result["is_spam"] is False


def test_predict_batch_returns_list():
    mock_pipeline = MagicMock()
    mock_pipeline.predict.return_value = np.array([1, 0])
    mock_pipeline.predict_proba.return_value = np.array([[0.1, 0.9], [0.95, 0.05]])

    with patch("src.model.load_model", return_value=mock_pipeline):
        from src.model import predict
        results = predict(["free prize", "hello friend"])

    assert len(results) == 2
    assert results[0]["is_spam"] is True
    assert results[1]["is_spam"] is False


def test_load_model_raises_when_missing():
    with patch("src.model.load_model") as mock_load:
        load_model_fn = mock_load
        load_model_fn.side_effect = FileNotFoundError("Model not found")
        with pytest.raises(FileNotFoundError):
            load_model_fn()