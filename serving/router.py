import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fraud_mlops.configuration.db_connection import MongoDBClient
from fraud_mlops.constants import AUDIT_COLLECTION_NAME
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger
from fraud_mlops.pipelines.prediction_pipeline import FraudPredictionPipeline
from fraud_mlops.schemas.prediction_schema import (
    PredictionResponse,
    TransactionRequest,
)

DEFAULT_CHALLENGER_PATH = (
    Path("artifacts")
    / "dvc_pipeline"
    / "model_trainer"
    / "trained_model"
    / "model.joblib"
)


class ShadowDeploymentRouter:
    """
    Production Traffic Router:
    - Live Lane: Serves user responses strictly from the Champion model.
    - Shadow Lane (Background): Runs Challenger silently on the exact same payload
      and persists full Champion + Shadow + SHAP audit logs to MongoDB Atlas.
    """

    def __init__(
        self,
        champion_path: Path | None = None,
        challenger_path: Path | None = DEFAULT_CHALLENGER_PATH,
    ) -> None:
        try:
            self.champion = FraudPredictionPipeline(model_path=champion_path)
            self.challenger: FraudPredictionPipeline | None = None

            if challenger_path is not None and challenger_path.exists():
                try:
                    self.challenger = FraudPredictionPipeline(model_path=challenger_path)
                    logger.info(
                        f"Shadow Mode ENABLED | Challenger loaded from: {challenger_path}"
                    )
                except Exception as err:
                    logger.warning(f"Shadow Challenger load skipped (non-fatal): {err}")
            else:
                logger.info("Shadow Mode standby: No Challenger model found on disk.")
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def predict_live(
        self,
        request: TransactionRequest,
        txn_count_10m: int,
        spend_10m: float,
        redis_cache_hit: bool,
        include_shap: bool = True,
    ) -> PredictionResponse:
        """Fast synchronous path: runs Champion model + SHAP and returns API response."""
        start_ts = time.perf_counter()
        result = self.champion.predict_single(
            request=request,
            txn_count_10m=txn_count_10m,
            spend_10m=spend_10m,
            include_shap=include_shap,
        )
        latency_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)

        return PredictionResponse(
            card_id=request.card_id,
            decision=result["decision"],
            is_fraud=result["is_fraud"],
            fraud_probability=result["fraud_probability"],
            threshold_used=result["threshold_used"],
            model_used=f"{result['model_used']}_champion",
            txn_count_10m=txn_count_10m,
            spend_10m=spend_10m,
            redis_cache_hit=redis_cache_hit,
            top_reason_codes=result["top_reason_codes"],
            latency_ms=latency_ms,
        )

    def run_shadow_and_audit(
        self,
        request: TransactionRequest,
        champion_response: PredictionResponse,
    ) -> None:
        """
        Non-blocking background task:
        1. Runs Shadow Challenger (if loaded) without affecting user latency.
        2. Saves Champion + Shadow + SHAP audit record to MongoDB Atlas.
        """
        shadow_result: dict[str, Any] | None = None
        if self.challenger is not None:
            try:
                raw_shadow = self.challenger.predict_single(
                    request=request,
                    txn_count_10m=champion_response.txn_count_10m,
                    spend_10m=champion_response.spend_10m,
                    include_shap=False,
                )
                shadow_result = {
                    "model_used": f"{raw_shadow['model_used']}_challenger_shadow",
                    "decision": raw_shadow["decision"],
                    "is_fraud": raw_shadow["is_fraud"],
                    "fraud_probability": raw_shadow["fraud_probability"],
                    "threshold_used": raw_shadow["threshold_used"],
                    "agreed_with_champion": (
                        raw_shadow["is_fraud"] == champion_response.is_fraud
                    ),
                }
                logger.info(
                    f"[SHADOW MODE] card={request.card_id} | "
                    f"Champion={champion_response.decision} ({champion_response.fraud_probability}) | "
                    f"Challenger={shadow_result['decision']} ({shadow_result['fraud_probability']}) | "
                    f"Agreed={shadow_result['agreed_with_champion']}"
                )
            except Exception as err:
                logger.warning(f"Shadow Challenger inference failed (non-fatal): {err}")

        # Persist permanent audit log to MongoDB Atlas (for RBI audit + Phase 6 Drift Monitor)
        try:
            mongo_client = MongoDBClient()
            audit_collection = mongo_client.database[AUDIT_COLLECTION_NAME]
            audit_doc = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "card_id": request.card_id,
                "features": {
                    "amount": request.amount,
                    "user_avg_amount": request.user_avg_amount,
                    "amount_to_avg_ratio": round(
                        request.amount / max(request.user_avg_amount, 1.0), 4
                    ),
                    "txn_hour": request.txn_hour,
                    "is_international": request.is_international,
                    "is_new_device": request.is_new_device,
                    "merchant_risk_score": request.merchant_risk_score,
                    "txn_count_10m": champion_response.txn_count_10m,
                    "spend_10m": champion_response.spend_10m,
                    "distance_from_home_km": request.distance_from_home_km,
                    "merchant_category": request.merchant_category,
                    "device_type": request.device_type,
                },
                "champion": {
                    "model_used": champion_response.model_used,
                    "decision": champion_response.decision,
                    "is_fraud": champion_response.is_fraud,
                    "fraud_probability": champion_response.fraud_probability,
                    "threshold_used": champion_response.threshold_used,
                    "latency_ms": champion_response.latency_ms,
                    "top_reason_codes": [
                        rc.model_dump() for rc in champion_response.top_reason_codes
                    ],
                },
                "shadow_challenger": shadow_result,
            }
            audit_collection.insert_one(audit_doc)
        except Exception as db_err:
            logger.warning(f"Audit log write to MongoDB skipped (non-fatal): {db_err}")
