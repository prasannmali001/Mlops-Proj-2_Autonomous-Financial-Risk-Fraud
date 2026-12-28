from typing import Any

from fastapi.testclient import TestClient

from fraud_mlops.schemas.prediction_schema import (
    PredictionResponse,
    ReasonCode,
    TransactionRequest,
)
from serving.app import app, state


class _FakeModel:
    model_name = "xgboost"
    optimal_threshold = 0.25


class _FakeChampion:
    model = _FakeModel()


class _FakeRouter:
    champion = _FakeChampion()
    challenger = None

    def predict_live(
        self,
        request: TransactionRequest,
        txn_count_10m: int,
        spend_10m: float,
        redis_cache_hit: bool,
        include_shap: bool = True,
    ) -> PredictionResponse:
        reasons = (
            [
                ReasonCode(
                    feature="amount_to_avg_ratio",
                    impact=1.42,
                    direction="INCREASES_RISK",
                )
            ]
            if include_shap
            else []
        )
        return PredictionResponse(
            card_id=request.card_id,
            decision="REJECTED",
            is_fraud=True,
            fraud_probability=0.91,
            threshold_used=0.25,
            model_used="xgboost_champion",
            txn_count_10m=txn_count_10m,
            spend_10m=spend_10m,
            redis_cache_hit=redis_cache_hit,
            top_reason_codes=reasons,
            latency_ms=4.2,
        )

    def run_shadow_and_audit(
        self,
        request: TransactionRequest,
        champion_response: PredictionResponse,
    ) -> None:
        return None


def _valid_payload() -> dict[str, Any]:
    return {
        "card_id": "CARD_1042",
        "amount": 45000.0,
        "user_avg_amount": 2000.0,
        "txn_hour": 2,
        "is_international": 1,
        "is_new_device": 1,
        "merchant_risk_score": 0.85,
        "distance_from_home_km": 120.5,
        "merchant_category": "crypto",
        "device_type": "web",
        "txn_count_10m": 4,
        "spend_10m": 95000.0,
    }


def test_health_endpoint_contract() -> None:
    state.router = _FakeRouter()  # type: ignore[assignment]
    state.redis_client = None
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["champion_model"] == "xgboost"


def test_predict_explain_valid_payload_returns_200() -> None:
    state.router = _FakeRouter()  # type: ignore[assignment]
    state.redis_client = None
    client = TestClient(app)

    resp = client.post("/predict-explain", json=_valid_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "REJECTED"
    assert body["is_fraud"] is True
    assert len(body["top_reason_codes"]) == 1


def test_predict_rejects_invalid_payload_with_422() -> None:
    """Negative amount and invalid txn_hour must be blocked by Pydantic v2."""
    state.router = _FakeRouter()  # type: ignore[assignment]
    state.redis_client = None
    client = TestClient(app)

    bad_payload = _valid_payload()
    bad_payload["amount"] = -500.0
    bad_payload["txn_hour"] = 99

    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422
