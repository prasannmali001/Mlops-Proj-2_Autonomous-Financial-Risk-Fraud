from typing import Literal

from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    """Strict Pydantic v2 API contract for incoming payment transactions."""

    card_id: str = Field(..., min_length=3, max_length=64, examples=["CARD_1042"])
    amount: float = Field(..., ge=1.0, le=10000000.0, examples=[45000.0])
    user_avg_amount: float = Field(..., ge=1.0, le=10000000.0, examples=[2000.0])
    txn_hour: int = Field(..., ge=0, le=23, examples=[2])
    is_international: int = Field(0, ge=0, le=1, examples=[1])
    is_new_device: int = Field(0, ge=0, le=1, examples=[1])
    merchant_risk_score: float = Field(..., ge=0.0, le=1.0, examples=[0.85])
    distance_from_home_km: float = Field(..., ge=0.0, le=20000.0, examples=[120.5])
    merchant_category: Literal[
        "grocery", "electronics", "travel", "crypto", "dining", "luxury"
    ] = Field(..., examples=["crypto"])
    device_type: Literal["mobile_app", "web", "pos_terminal"] = Field(
        ..., examples=["web"]
    )

    # Optional velocity overrides (auto-enriched by Redis in live serving)
    txn_count_10m: int | None = Field(default=None, ge=0, le=500)
    spend_10m: float | None = Field(default=None, ge=0.0)


class ReasonCode(BaseModel):
    """Single SHAP explainability driver for Banking/RBI compliance."""

    feature: str
    impact: float
    direction: Literal["INCREASES_RISK", "DECREASES_RISK"]


class PredictionResponse(BaseModel):
    """Standardized real-time fraud decision response."""

    card_id: str
    decision: Literal["APPROVED", "REJECTED"]
    is_fraud: bool
    fraud_probability: float
    threshold_used: float
    model_used: str
    txn_count_10m: int
    spend_10m: float
    redis_cache_hit: bool
    top_reason_codes: list[ReasonCode]
    latency_ms: float
