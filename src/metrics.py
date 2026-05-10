"""
Prometheus metrics for the spam classifier API.
Exposes /metrics endpoint for Prometheus scraping.
"""
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from fastapi import Request, Response
import time

# ── Metrics ───────────────────────────────────────────────────────────────────

REQUEST_COUNT = Counter(
    "spam_api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status_code"]
)

REQUEST_LATENCY = Histogram(
    "spam_api_request_duration_seconds",
    "API request latency in seconds",
    ["endpoint"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
)

PREDICTION_COUNT = Counter(
    "spam_predictions_total",
    "Total predictions made",
    ["label"]  # spam or ham
)

SPAM_PROBABILITY = Histogram(
    "spam_probability_distribution",
    "Distribution of spam probabilities",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)

MODEL_LOADED = Gauge(
    "spam_model_loaded",
    "Whether the model is loaded (1=yes, 0=no)"
)

FEEDBACK_COUNT = Counter(
    "spam_feedback_total",
    "Total feedback submissions",
    ["correct"]  # true or false
)


# ── Middleware ────────────────────────────────────────────────────────────────

async def prometheus_middleware(request: Request, call_next):
    """Track request count and latency for every endpoint."""
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start

    endpoint = request.url.path
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=endpoint,
        status_code=response.status_code
    ).inc()

    REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
    return response


def track_prediction(label: str, spam_probability: float):
    """Call this after every prediction."""
    PREDICTION_COUNT.labels(label=label).inc()
    SPAM_PROBABILITY.observe(spam_probability)


def track_feedback(correct: bool):
    """Call this after every feedback submission."""
    FEEDBACK_COUNT.labels(correct=str(correct).lower()).inc()


def set_model_loaded(loaded: bool):
    MODEL_LOADED.set(1 if loaded else 0)


def metrics_response():
    """Return Prometheus metrics as HTTP response."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )