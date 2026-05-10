

"""
FastAPI application — Email Spam Classifier
Full MLOps pipeline: API + Prometheus metrics + Feedback loop + Auto-retraining
"""
import os
import json
import time
import logging
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.model import load_model, predict, predict_single
from src.metrics import (
    prometheus_middleware, metrics_response,
    track_prediction, track_feedback, set_model_loaded
)
from src.feedback import init_db, save_feedback, get_feedback_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up...")
    init_db()
    try:
        load_model()
        set_model_loaded(True)
        logger.info("Model ready.")
    except FileNotFoundError as e:
        set_model_loaded(False)
        logger.error(str(e))
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Email Spam Classifier API",
    description="Full MLOps: FastAPI + MLflow + Prometheus + Feedback Loop + Auto-Retraining",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.middleware("http")(prometheus_middleware)


class EmailRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)

    @field_validator("text")
    @classmethod
    def strip_text(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("Text cannot be empty")
        return v

    model_config = {"json_schema_extra": {"example": {"text": "Congratulations! You've won a $1000 gift card!"}}}


class BatchEmailRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=50)

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, v):
        if any(len(t.strip()) == 0 for t in v):
            raise ValueError("All texts must be non-empty")
        return [t.strip() for t in v]


class FeedbackRequest(BaseModel):
    text: str = Field(..., min_length=1)
    predicted: str = Field(..., pattern="^(spam|ham)$")
    correct: bool
    true_label: Optional[str] = Field(None, pattern="^(spam|ham)$")


class PredictionResult(BaseModel):
    label: str
    is_spam: bool
    spam_probability: float
    ham_probability: float
    confidence: float


class SinglePredictionResponse(BaseModel):
    success: bool
    prediction: PredictionResult
    text_preview: str
    processing_time_ms: float


class BatchPredictionResponse(BaseModel):
    success: bool
    count: int
    predictions: List[PredictionResult]
    processing_time_ms: float


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def root():
    html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(html_path):
        with open(html_path) as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Spam Classifier</h1><p><a href='/docs'>API Docs</a></p>")


@app.get("/health", tags=["System"])
async def health():
    try:
        load_model()
        model_loaded = True
        set_model_loaded(True)
    except Exception:
        model_loaded = False
        set_model_loaded(False)
    return {"status": "healthy" if model_loaded else "degraded", "model_loaded": model_loaded, "version": "2.0.0"}


@app.get("/metrics-data", tags=["System"])
async def model_metrics():
    meta_path = "models/metadata.json"
    if not os.path.exists(meta_path):
        raise HTTPException(status_code=404, detail="Train the model first.")
    with open(meta_path) as f:
        return JSONResponse(content=json.load(f))


@app.get("/metrics", tags=["System"], include_in_schema=False)
async def prometheus_metrics():
    return metrics_response()


@app.post("/predict", response_model=SinglePredictionResponse, tags=["Prediction"])
async def predict_single_email(request: EmailRequest):
    start = time.time()
    try:
        result = predict_single(request.text)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=str(e))

    track_prediction(result["label"], result["spam_probability"])
    return SinglePredictionResponse(
        success=True,
        prediction=PredictionResult(**result),
        text_preview=request.text[:100] + ("…" if len(request.text) > 100 else ""),
        processing_time_ms=round((time.time() - start) * 1000, 2),
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchEmailRequest):
    start = time.time()
    try:
        results = predict(request.texts)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    for r in results:
        track_prediction(r["label"], r["spam_probability"])

    return BatchPredictionResponse(
        success=True,
        count=len(results),
        predictions=[PredictionResult(**r) for r in results],
        processing_time_ms=round((time.time() - start) * 1000, 2),
    )


@app.post("/feedback", tags=["Feedback"])
async def submit_feedback(request: FeedbackRequest):
    if not request.correct and request.true_label is None:
        raise HTTPException(status_code=422, detail="true_label required when correct=false")

    total = save_feedback(
        text=request.text,
        predicted=request.predicted,
        correct=request.correct,
        true_label=request.true_label
    )
    track_feedback(request.correct)
    return {"success": True, "message": "Feedback saved. Thank you!", "total_feedback": total}


@app.get("/feedback/stats", tags=["Feedback"])
async def feedback_stats():
    return get_feedback_stats()


@app.get("/examples", tags=["Prediction"])
async def get_examples():
    return {
        "spam_examples": [
            "WINNER!! You've been selected for a $1,000 gift card. Call now!",
            "Free entry to win FA Cup Final tickets! Text FA to 87121",
            "URGENT: Your account suspended. Verify now: bit.ly/xxxxx",
        ],
        "ham_examples": [
            "Hey, are we still on for lunch tomorrow at 1pm?",
            "Please review the attached Q3 report before Thursday's meeting.",
            "Your Amazon order has shipped and arrives by Friday.",
        ],
    }


# """
# FastAPI application for Email Spam Classifier.
# Production-ready with health checks, rate limiting awareness, and structured responses.
# """
# import os
# import json
# import time
# import logging
# from contextlib import asynccontextmanager
# from typing import List, Optional

# from fastapi import FastAPI, HTTPException, Request
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.staticfiles import StaticFiles
# from fastapi.responses import HTMLResponse, JSONResponse
# from pydantic import BaseModel, Field, field_validator

# from src.model import load_model, predict, predict_single

# logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
# logger = logging.getLogger(__name__)

# # ── Startup/shutdown ──────────────────────────────────────────────────────────

# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     logger.info("Starting up — loading model into memory…")
#     try:
#         load_model()
#         logger.info("Model ready.")
#     except FileNotFoundError as e:
#         logger.error(str(e))
#     yield
#     logger.info("Shutting down.")


# # ── App ───────────────────────────────────────────────────────────────────────

# app = FastAPI(
#     title="Email Spam Classifier API",
#     description="ML-powered spam detection with MLflow tracking. Classify emails as spam or ham.",
#     version="1.0.0",
#     lifespan=lifespan,
#     docs_url="/docs",
#     redoc_url="/redoc",
# )

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )


# # ── Schemas ───────────────────────────────────────────────────────────────────

# class EmailRequest(BaseModel):
#     text: str = Field(..., min_length=1, max_length=10000, description="Email body text to classify")

#     @field_validator("text")
#     @classmethod
#     def strip_text(cls, v):
#         return v.strip()

#     model_config = {"json_schema_extra": {"example": {"text": "Congratulations! You've won a $1000 Walmart gift card. Click here to claim now!"}}}


# class BatchEmailRequest(BaseModel):
#     texts: List[str] = Field(..., min_length=1, max_length=50, description="List of email texts (max 50)")

#     @field_validator("texts")
#     @classmethod
#     def validate_texts(cls, v):
#         if any(len(t.strip()) == 0 for t in v):
#             raise ValueError("All texts must be non-empty")
#         return [t.strip() for t in v]


# class PredictionResult(BaseModel):
#     label: str
#     is_spam: bool
#     spam_probability: float
#     ham_probability: float
#     confidence: float


# class SinglePredictionResponse(BaseModel):
#     success: bool
#     prediction: PredictionResult
#     text_preview: str
#     processing_time_ms: float


# class BatchPredictionResponse(BaseModel):
#     success: bool
#     count: int
#     predictions: List[PredictionResult]
#     processing_time_ms: float


# class HealthResponse(BaseModel):
#     status: str
#     model_loaded: bool
#     version: str


# # ── Middleware: request timing ────────────────────────────────────────────────

# @app.middleware("http")
# async def add_process_time_header(request: Request, call_next):
#     start = time.time()
#     response = await call_next(request)
#     duration = (time.time() - start) * 1000
#     response.headers["X-Process-Time-Ms"] = str(round(duration, 2))
#     return response


# # ── Routes ────────────────────────────────────────────────────────────────────

# @app.get("/", response_class=HTMLResponse, include_in_schema=False)
# async def root():
#     """Serve the web UI."""
#     html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
#     if os.path.exists(html_path):
#         with open(html_path) as f:
#             return HTMLResponse(content=f.read())
#     return HTMLResponse(content="<h1>Spam Classifier API</h1><p>Visit <a href='/docs'>/docs</a> for API documentation.</p>")


# @app.get("/health", response_model=HealthResponse, tags=["System"])
# async def health():
#     """Health check endpoint — used by Render and load balancers."""
#     try:
#         load_model()
#         model_loaded = True
#     except Exception:
#         model_loaded = False

#     return HealthResponse(
#         status="healthy" if model_loaded else "degraded",
#         model_loaded=model_loaded,
#         version="1.0.0",
#     )


# @app.get("/metrics", tags=["System"])
# async def model_metrics():
#     """Return training metrics from the last model run."""
#     meta_path = "models/metadata.json"
#     if not os.path.exists(meta_path):
#         raise HTTPException(status_code=404, detail="No model metadata found. Train the model first.")
#     with open(meta_path) as f:
#         return JSONResponse(content=json.load(f))


# @app.post("/predict", response_model=SinglePredictionResponse, tags=["Prediction"])
# async def predict_single_email(request: EmailRequest):
#     """Classify a single email as spam or ham."""
#     start = time.time()
#     try:
#         result = predict_single(request.text)
#     except FileNotFoundError as e:
#         raise HTTPException(status_code=503, detail=str(e))
#     except Exception as e:
#         logger.exception("Prediction error")
#         raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

#     return SinglePredictionResponse(
#         success=True,
#         prediction=PredictionResult(**result),
#         text_preview=request.text[:100] + ("…" if len(request.text) > 100 else ""),
#         processing_time_ms=round((time.time() - start) * 1000, 2),
#     )


# @app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
# async def predict_batch(request: BatchEmailRequest):
#     """Classify up to 50 emails in a single request."""
#     start = time.time()
#     try:
#         results = predict(request.texts)
#     except FileNotFoundError as e:
#         raise HTTPException(status_code=503, detail=str(e))
#     except Exception as e:
#         logger.exception("Batch prediction error")
#         raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

#     return BatchPredictionResponse(
#         success=True,
#         count=len(results),
#         predictions=[PredictionResult(**r) for r in results],
#         processing_time_ms=round((time.time() - start) * 1000, 2),
#     )


# @app.get("/examples", tags=["Prediction"])
# async def get_examples():
#     """Return example spam and ham emails for testing."""
#     return {
#         "spam_examples": [
#             "WINNER!! You have been selected to receive a $1,000 prize. Call now: 0800-123-4567",
#             "Free entry in 2 a weekly competition to win FA Cup Final tickets!",
#             "Urgent! Your account has been compromised. Click here to verify: bit.ly/xxxx",
#         ],
#         "ham_examples": [
#             "Hey, are we still on for lunch tomorrow at 1pm?",
#             "Please find attached the Q3 financial report for your review.",
#             "Your Amazon order has shipped and will arrive by Thursday.",
#         ],
#     }