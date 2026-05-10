# 📧 Email Spam Classifier — Production MLOps Project

End-to-end spam classifier with **FastAPI**, **scikit-learn**, and **MLflow**, deployable to **Render** for free.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green) ![MLflow](https://img.shields.io/badge/MLflow-2.17-orange) ![Docker](https://img.shields.io/badge/Docker-ready-blue)

---

## 🏗 Architecture

```
spam-classifier/
├── src/
│   ├── train.py          # Training pipeline + MLflow experiment tracking
│   ├── model.py          # Inference module (cached model loading)
│   └── download_data.py  # UCI dataset downloader
├── app.py                # FastAPI application (API + serves UI)
├── static/
│   └── index.html        # Web UI
├── tests/
│   ├── test_api.py       # API integration tests
│   └── test_model.py     # Model unit tests
├── models/               # Trained model artifacts
├── .github/workflows/
│   └── ci.yml            # GitHub Actions CI (lint + test + docker build)
├── Dockerfile            # Multi-stage production Docker image
├── render.yaml           # Render deployment blueprint
└── Makefile              # Developer shortcuts
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
make install
# or: pip install -r requirements-dev.txt
```

### 2. Download data
```bash
make data
# Downloads SMS Spam Collection from UCI ML Repository → data/spam.csv
```

### 3. Train the model
```bash
make train
# Trains LogisticRegression + NaiveBayes, tracks both with MLflow
# Best model saved to models/spam_classifier.joblib
```

### 4. Run the API locally
```bash
make run
# Starts FastAPI on http://localhost:8000
```

### 5. Open the UI
Visit [http://localhost:8000](http://localhost:8000) — paste any email and classify it.

### 6. View MLflow experiments
```bash
make mlflow-ui
# Open http://localhost:5000 — compare runs, metrics, artifacts
```

---

## 🧪 Tests

```bash
make test
# Runs pytest with coverage report
```

```bash
make lint
# Ruff linter check
```

---

## 🐳 Docker

```bash
make docker-build
make docker-run
# App available at http://localhost:8000
```

---

## ☁️ Deploy to Render (Free)

### Option A: render.yaml (Blueprint — recommended)
1. Push this repo to GitHub
2. Go to [render.com](https://render.com) → **New** → **Blueprint**
3. Connect your GitHub repo
4. Render reads `render.yaml` and deploys automatically

### Option B: Manual
1. Go to Render → **New Web Service**
2. Connect your repo
3. Set **Environment**: Docker
4. Set **Health Check Path**: `/health`
5. Add env var: `MODEL_PATH=/app/models/spam_classifier.joblib`
6. Deploy

> **Note:** Render free tier spins down after 15 min of inactivity (cold starts ~30s). Upgrade to Starter ($7/mo) to avoid this.

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/health` | Health check (model status) |
| `GET` | `/metrics` | Last training metrics |
| `POST` | `/predict` | Classify a single email |
| `POST` | `/predict/batch` | Classify up to 50 emails |
| `GET` | `/examples` | Sample spam/ham texts |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/redoc` | ReDoc UI |

### Example: Single prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Congratulations! You have won a free iPhone. Click here!"}'
```

Response:
```json
{
  "success": true,
  "prediction": {
    "label": "spam",
    "is_spam": true,
    "spam_probability": 0.9812,
    "ham_probability": 0.0188,
    "confidence": 0.9812
  },
  "text_preview": "Congratulations! You have won a free iPhone. Click here!",
  "processing_time_ms": 4.2
}
```

---

## 🧠 Model Details

| Component | Choice | Reason |
|-----------|--------|--------|
| Vectorizer | TF-IDF (10k features, 1-2 ngrams) | Fast, interpretable, handles spam vocabulary well |
| Classifier | Logistic Regression (balanced) | Outperforms NB on F1, handles class imbalance |
| Pipeline | sklearn Pipeline | Prevents data leakage, single serializable artifact |
| Tracking | MLflow (local file store) | Zero infra cost, experiment comparison |

Typical metrics on SMS Spam Collection:

| Metric | Score |
|--------|-------|
| Accuracy | ~98.5% |
| Precision | ~97% |
| Recall | ~95% |
| F1 | ~96% |
| ROC AUC | ~99% |

---

## 🔄 MLOps Pipeline

```
Download Data → Train (LR + NB) → MLflow tracks both runs
                                          ↓
                              Best model registered to
                              MLflow Model Registry
                                          ↓
                              Saved to models/ directory
                                          ↓
                              FastAPI loads on startup
                              (cached in memory with lru_cache)
                                          ↓
                              Docker → Render deployment
```

---

## 📦 CI/CD (GitHub Actions)

On every push to `main`:
1. **Lint** with ruff
2. **Test** with pytest + coverage
3. **Docker build** check (validates image builds successfully)

---

## 🛠 Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `models/spam_classifier.joblib` | Path to trained model |
| `PORT` | `8000` | API server port |