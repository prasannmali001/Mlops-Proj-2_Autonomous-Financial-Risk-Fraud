from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator

from fraud_mlops.configuration.redis_connection import RedisFeatureClient
from fraud_mlops.constants import APP_HOST, APP_PORT
from fraud_mlops.logger import logger
from fraud_mlops.schemas.prediction_schema import (
    PredictionResponse,
    TransactionRequest,
)
from serving.router import ShadowDeploymentRouter

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

# Custom Business Prometheus Metrics (Scraped in Phase 6 Grafana Dashboard)
FRAUD_PREDICTIONS_TOTAL = Counter(
    "fraud_predictions_total",
    "Total number of fraud predictions served",
    ["decision", "model_used"],
)
REDIS_CACHE_HITS_TOTAL = Counter(
    "redis_velocity_cache_hits_total",
    "Total Redis online velocity cache hits vs fallbacks",
    ["status"],
)


class AppState:
    """Holds singleton runtime services loaded once at FastAPI startup."""

    router: ShadowDeploymentRouter | None = None
    redis_client: RedisFeatureClient | None = None


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Loads Champion/Shadow models and Redis client once on startup."""
    logger.info("Starting Autonomous Fraud Detection FastAPI service...")
    state.router = ShadowDeploymentRouter()
    state.redis_client = RedisFeatureClient()
    logger.info("FastAPI startup complete. Ready to serve live transactions.")
    yield
    logger.info("Shutting down Autonomous Fraud Detection FastAPI service.")


app = FastAPI(
    title="Autonomous Financial Risk & Fraud Detection API",
    description=(
        "Production-grade MLOps inference service with Calibrated XGBoost Champion, "
        "Shadow Mode Challenger, Redis Online Velocity Cache, SHAP Top-3 Reason Codes, "
        "and Prometheus Observability."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Mount static assets & Jinja2 HTML templates
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Auto-expose /metrics endpoint for Prometheus & Grafana
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


def _resolve_velocity(payload: TransactionRequest) -> tuple[int, float, bool]:
    """
    Enriches transaction with real-time 10-min velocity from Redis Online Store.
    Allows explicit overrides in payload for deterministic testing.
    """
    if payload.txn_count_10m is not None and payload.spend_10m is not None:
        REDIS_CACHE_HITS_TOTAL.labels(status="override").inc()
        return int(payload.txn_count_10m), float(payload.spend_10m), False

    if state.redis_client is not None:
        vel = state.redis_client.get_and_update_velocity(
            card_id=payload.card_id,
            amount=payload.amount,
        )
        hit = bool(vel["cache_hit"])
        REDIS_CACHE_HITS_TOTAL.labels(status="hit" if hit else "fallback").inc()
        return int(vel["txn_count_10m"]), float(vel["spend_10m"]), hit

    REDIS_CACHE_HITS_TOTAL.labels(status="fallback").inc()
    return 1, float(payload.amount), False


def _execute_prediction(
    payload: TransactionRequest,
    background_tasks: BackgroundTasks,
    include_shap: bool,
) -> PredictionResponse:
    if state.router is None:
        raise HTTPException(status_code=503, detail="Model router is not initialized.")

    txn_count_10m, spend_10m, cache_hit = _resolve_velocity(payload)
    response = state.router.predict_live(
        request=payload,
        txn_count_10m=txn_count_10m,
        spend_10m=spend_10m,
        redis_cache_hit=cache_hit,
        include_shap=include_shap,
    )

    # Record live business metric for Prometheus/Grafana
    FRAUD_PREDICTIONS_TOTAL.labels(
        decision=response.decision,
        model_used=response.model_used,
    ).inc()

    # Non-blocking Shadow Challenger + MongoDB Atlas Audit Log
    background_tasks.add_task(state.router.run_shadow_and_audit, payload, response)
    return response


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def dashboard(request: Request) -> HTMLResponse:
    """Serves the interactive Fintech Fraud Risk Simulator UI."""
    return templates.TemplateResponse(request=request, name="index.html", context={})


@app.get("/health")
async def health_check() -> dict[str, Any]:
    """Liveness & readiness probe for Docker, Load Balancers, and Monitoring."""
    router_ready = state.router is not None
    champion_model = state.router.champion.model if state.router else None
    redis_connected = bool(state.redis_client and state.redis_client.client is not None)

    return {
        "status": "healthy" if router_ready else "degraded",
        "champion_model": champion_model.model_name if champion_model else None,
        "optimal_threshold": champion_model.optimal_threshold if champion_model else None,
        "shadow_mode_enabled": bool(state.router and state.router.challenger is not None),
        "redis_online_store": "connected" if redis_connected else "fallback_mode",
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_fast(
    payload: TransactionRequest,
    background_tasks: BackgroundTasks,
) -> PredictionResponse:
    """Ultra-low-latency fraud decision endpoint (SHAP skipped for max throughput)."""
    return _execute_prediction(
        payload=payload,
        background_tasks=background_tasks,
        include_shap=False,
    )


@app.post("/predict-explain", response_model=PredictionResponse)
async def predict_with_explanation(
    payload: TransactionRequest,
    background_tasks: BackgroundTasks,
) -> PredictionResponse:
    """RBI-compliant fraud decision endpoint with Top-3 SHAP Reason Codes."""
    return _execute_prediction(
        payload=payload,
        background_tasks=background_tasks,
        include_shap=True,
    )


if __name__ == "__main__":
    uvicorn.run("serving.app:app", host=APP_HOST, port=APP_PORT, reload=True)
