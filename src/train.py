"""
Train email spam classifier with MLflow experiment tracking.
Run: python src/train.py
"""
import os
import json
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import GridSearchCV
import joblib
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATA_PATH = "data/spam.csv"
MODEL_DIR = "models"
MLFLOW_TRACKING_URI = "mlruns"
EXPERIMENT_NAME = "spam-classifier"
REGISTERED_MODEL_NAME = "spam-classifier-prod"


def load_data(path: str) -> pd.DataFrame:
    """Load and clean the SMS/Email spam dataset."""
    df = pd.read_csv(path, encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "text"]
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    logger.info(f"Loaded {len(df)} samples | spam: {df['label_num'].sum()} | ham: {(df['label_num']==0).sum()}")
    return df


def build_pipeline(model_type: str = "lr") -> Pipeline:
    """Build a text classification pipeline."""
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"\w{1,}",
        stop_words="english",
    )
    if model_type == "lr":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")
    else:
        clf = MultinomialNB(alpha=0.1)

    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def log_metrics(run_name: str, y_true, y_pred, y_prob=None) -> dict:
    """Compute and log all classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    if y_prob is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)

    mlflow.log_metrics(metrics)
    cm = confusion_matrix(y_true, y_pred).tolist()
    mlflow.log_dict({"confusion_matrix": cm}, "confusion_matrix.json")

    logger.info(f"\n{classification_report(y_true, y_pred, target_names=['ham','spam'])}")
    return metrics


def train():
    os.makedirs(MODEL_DIR, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label_num"], test_size=0.2, random_state=42, stratify=df["label_num"]
    )

    best_f1 = 0
    best_run_id = None

    for model_type, model_name in [("lr", "LogisticRegression"), ("nb", "NaiveBayes")]:
        with mlflow.start_run(run_name=model_name) as run:
            logger.info(f"Training {model_name}...")
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("test_size", len(X_test))

            pipeline = build_pipeline(model_type)
            pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline.named_steps["clf"], "predict_proba") else None

            metrics = log_metrics(model_name, y_test, y_pred, y_prob)
            mlflow.log_param("tfidf_max_features", 10000)
            mlflow.log_param("tfidf_ngram_range", "(1,2)")

            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model",
                registered_model_name=REGISTERED_MODEL_NAME,
                input_example=["Free entry to win $1000 now!!!"],
            )

            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_run_id = run.info.run_id
                best_pipeline = pipeline
                best_metrics = metrics

    # Save best model to disk for serving
    model_path = os.path.join(MODEL_DIR, "spam_classifier.joblib")
    joblib.dump(best_pipeline, model_path)
    logger.info(f"Best model saved to {model_path} | F1={best_f1:.4f} | run_id={best_run_id}")

    # Save metadata
    meta = {"best_run_id": best_run_id, "best_f1": best_f1, **best_metrics}
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return best_pipeline, best_metrics


if __name__ == "__main__":
    train()