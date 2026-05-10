"""
Feedback loop + auto-retraining pipeline.
- Stores user feedback in SQLite (works locally and on Render with persistent disk)
- Triggers retraining when enough feedback accumulates
"""
import os
import json
import sqlite3
import logging
import threading
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

DB_PATH = os.environ.get("FEEDBACK_DB_PATH", "data/feedback.db")
RETRAIN_THRESHOLD = int(os.environ.get("RETRAIN_THRESHOLD", "50"))  # retrain after 50 feedbacks


# ── Database setup ────────────────────────────────────────────────────────────

def init_db():
    """Initialize SQLite database for feedback storage."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            text        TEXT NOT NULL,
            predicted   TEXT NOT NULL,
            correct     INTEGER NOT NULL,  -- 1=correct, 0=wrong
            true_label  TEXT,              -- user's correction (spam/ham)
            timestamp   TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS retrain_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT NOT NULL,
            reason      TEXT,
            feedback_count INTEGER,
            result      TEXT
        )
    """)
    conn.commit()
    conn.close()
    logger.info(f"Feedback DB initialized at {DB_PATH}")


# ── Feedback storage ──────────────────────────────────────────────────────────

def save_feedback(
    text: str,
    predicted: str,
    correct: bool,
    true_label: Optional[str] = None
) -> int:
    """Save user feedback. Returns total feedback count."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO feedback (text, predicted, correct, true_label, timestamp)
        VALUES (?, ?, ?, ?, ?)
    """, (text, predicted, int(correct), true_label, datetime.utcnow().isoformat()))
    conn.commit()

    count = conn.execute("SELECT COUNT(*) FROM feedback WHERE correct=0").fetchone()[0]
    total = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    conn.close()

    logger.info(f"Feedback saved | total={total} | wrong_predictions={count}")

    # Trigger retraining in background if threshold reached
    if count >= RETRAIN_THRESHOLD:
        logger.info(f"Retraining threshold reached ({count} wrong predictions). Triggering retrain...")
        thread = threading.Thread(target=retrain_from_feedback, daemon=True)
        thread.start()

    return total


def get_feedback_stats() -> dict:
    """Return feedback statistics."""
    conn = sqlite3.connect(DB_PATH)
    total = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    correct = conn.execute("SELECT COUNT(*) FROM feedback WHERE correct=1").fetchone()[0]
    wrong = conn.execute("SELECT COUNT(*) FROM feedback WHERE correct=0").fetchone()[0]
    spam_corrections = conn.execute(
        "SELECT COUNT(*) FROM feedback WHERE true_label='spam'"
    ).fetchone()[0]
    ham_corrections = conn.execute(
        "SELECT COUNT(*) FROM feedback WHERE true_label='ham'"
    ).fetchone()[0]
    last_retrain = conn.execute(
        "SELECT timestamp FROM retrain_log ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()

    return {
        "total_feedback": total,
        "correct_predictions": correct,
        "wrong_predictions": wrong,
        "accuracy_from_feedback": round(correct / total, 4) if total > 0 else None,
        "spam_corrections": spam_corrections,
        "ham_corrections": ham_corrections,
        "retrain_threshold": RETRAIN_THRESHOLD,
        "retraining_in": max(0, RETRAIN_THRESHOLD - wrong),
        "last_retrain": last_retrain[0] if last_retrain else None,
    }


# ── Retraining ────────────────────────────────────────────────────────────────

def retrain_from_feedback():
    """
    Retrain model using original data + user-corrected feedback samples.
    Runs in a background thread so it doesn't block the API.
    """
    try:
        import pandas as pd
        import joblib
        from sklearn.pipeline import Pipeline
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score
        from sklearn.model_selection import train_test_split

        logger.info("Starting retraining from feedback...")

        # Load original training data
        original = pd.read_csv("data/spam.csv", encoding="latin-1")[["v1", "v2"]]
        original.columns = ["label", "text"]
        original["label_num"] = original["label"].map({"ham": 0, "spam": 1})

        # Load corrected feedback samples
        conn = sqlite3.connect(DB_PATH)
        feedback_df = pd.read_sql("""
            SELECT text, true_label as label
            FROM feedback
            WHERE correct=0 AND true_label IS NOT NULL
        """, conn)
        conn.close()

        if len(feedback_df) > 0:
            feedback_df["label_num"] = feedback_df["label"].map({"ham": 0, "spam": 1})
            # Combine: repeat feedback samples 3x to give them more weight
            combined = pd.concat([
                original[["text", "label_num"]],
                pd.concat([feedback_df[["text", "label_num"]]] * 3)
            ], ignore_index=True)
        else:
            combined = original[["text", "label_num"]]

        combined.dropna(inplace=True)
        X_train, X_test, y_train, y_test = train_test_split(
            combined["text"], combined["label_num"],
            test_size=0.2, random_state=42, stratify=combined["label_num"]
        )

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
        ])
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        new_f1 = f1_score(y_test, y_pred)

        # Only replace model if it's better or equal
        old_meta_path = "models/metadata.json"
        old_f1 = 0
        if os.path.exists(old_meta_path):
            with open(old_meta_path) as f:
                old_f1 = json.load(f).get("best_f1", 0)

        result = "skipped"
        if new_f1 >= old_f1 - 0.01:  # allow 1% tolerance
            joblib.dump(pipeline, "models/spam_classifier.joblib")
            # Reload cached model
            from src.model import load_model
            load_model.cache_clear()
            result = f"success (F1: {old_f1:.4f} → {new_f1:.4f})"
            logger.info(f"Retraining complete. {result}")
        else:
            result = f"skipped - new model worse (F1: {new_f1:.4f} < {old_f1:.4f})"
            logger.warning(result)

        # Log retrain event
        conn = sqlite3.connect(DB_PATH)
        wrong_count = conn.execute("SELECT COUNT(*) FROM feedback WHERE correct=0").fetchone()[0]
        conn.execute("""
            INSERT INTO retrain_log (timestamp, reason, feedback_count, result)
            VALUES (?, ?, ?, ?)
        """, (datetime.utcnow().isoformat(), "threshold_reached", wrong_count, result))
        conn.commit()
        conn.close()

    except Exception as e:
        logger.exception(f"Retraining failed: {e}")