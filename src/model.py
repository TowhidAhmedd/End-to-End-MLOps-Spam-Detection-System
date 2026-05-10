"""
Model inference module — loads trained pipeline and exposes predict functions.
"""
import os
import joblib
import logging
from functools import lru_cache
from typing import List

logger = logging.getLogger(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "models/spam_classifier.joblib")


@lru_cache(maxsize=1)
def load_model():
    """Load model once and cache it in memory."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run `python src/train.py` first to train and save the model."
        )
    logger.info(f"Loading model from {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    logger.info("Model loaded successfully.")
    return model


def predict(texts: List[str]) -> List[dict]:
    """
    Predict spam/ham for a list of email texts.
    Returns list of dicts with label, confidence, and score.
    """
    model = load_model()
    preds = model.predict(texts)
    probs = model.predict_proba(texts)

    results = []
    for text, pred, prob in zip(texts, preds, probs):
        spam_prob = float(prob[1])
        results.append({
            "label": "spam" if pred == 1 else "ham",
            "is_spam": bool(pred == 1),
            "spam_probability": round(spam_prob, 4),
            "ham_probability": round(float(prob[0]), 4),
            "confidence": round(max(prob), 4),
        })
    return results


def predict_single(text: str) -> dict:
    """Convenience wrapper for a single email."""
    return predict([text])[0]