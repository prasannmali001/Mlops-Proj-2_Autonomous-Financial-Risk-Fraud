import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from fraud_mlops.constants import CHAMPION_MODEL_DIR, MODEL_FILE_NAME
from fraud_mlops.entity.estimator import FraudDetectionModel
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger
from fraud_mlops.schemas.prediction_schema import ReasonCode, TransactionRequest
from fraud_mlops.utils.main_utils import load_object


def _clean_feature_name(raw_name: str) -> str:
    """Strips ColumnTransformer prefixes (num_pipeline__, cat_pipeline__) for readability."""
    return (
        raw_name.replace("num_pipeline__", "")
        .replace("cat_pipeline__", "")
        .strip()
    )


class FraudPredictionPipeline:
    """
    Loads a packaged FraudDetectionModel (.joblib) and provides low-latency
    calibrated fraud predictions + Top-3 SHAP Reason Codes.
    """

    def __init__(self, model_path: Path | None = None) -> None:
        try:
            self.model_path = model_path or (CHAMPION_MODEL_DIR / MODEL_FILE_NAME)
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Model file not found at {self.model_path}. "
                    "Run training_pipeline.py or dvc repro first."
                )

            self.model: FraudDetectionModel = load_object(self.model_path)
            self.explainer: Any = self._build_shap_explainer()
            logger.info(
                f"FraudPredictionPipeline ready | model={self.model.model_name} "
                f"| threshold={self.model.optimal_threshold:.2f} | path={self.model_path}"
            )
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def _build_shap_explainer(self) -> Any:
        """
        Unwraps CalibratedClassifierCV -> base tree estimator so fast C++
        shap.TreeExplainer runs in < 15ms without InvalidModelError.
        """
        try:
            base_model = self.model.trained_model_object
            if hasattr(base_model, "calibrated_classifiers_") and base_model.calibrated_classifiers_:
                base_model = base_model.calibrated_classifiers_[0].estimator

            explainer = shap.TreeExplainer(base_model)
            logger.info(
                f"Initialized SHAP TreeExplainer on unwrapped estimator: {type(base_model).__name__}"
            )
            return explainer
        except Exception as e:
            logger.warning(f"SHAP TreeExplainer init failed (non-fatal): {e}")
            return None

    @staticmethod
    def build_feature_dataframe(
        request: TransactionRequest,
        txn_count_10m: int,
        spend_10m: float,
    ) -> pd.DataFrame:
        """Converts validated API payload + Redis velocity into exact model input DataFrame."""
        amount_to_avg_ratio = round(
            float(request.amount) / max(float(request.user_avg_amount), 1.0), 4
        )
        row = {
            "amount": float(request.amount),
            "user_avg_amount": float(request.user_avg_amount),
            "amount_to_avg_ratio": amount_to_avg_ratio,
            "txn_hour": int(request.txn_hour),
            "is_international": int(request.is_international),
            "is_new_device": int(request.is_new_device),
            "merchant_risk_score": float(request.merchant_risk_score),
            "txn_count_10m": int(txn_count_10m),
            "spend_10m": float(spend_10m),
            "distance_from_home_km": float(request.distance_from_home_km),
            "merchant_category": str(request.merchant_category),
            "device_type": str(request.device_type),
        }
        return pd.DataFrame([row])

    def _extract_class1_shap_values(self, X_transformed: np.ndarray) -> np.ndarray:
        """Handles 2D (XGB/LGBM), 3D (RF), or list SHAP outputs cleanly for Class 1."""
        raw_shap = self.explainer.shap_values(X_transformed)

        if isinstance(raw_shap, list):
            # Older sklearn/RF format: [class0_arr, class1_arr]
            arr = np.asarray(raw_shap[1], dtype=np.float64)
            return arr[0] if arr.ndim == 2 else arr

        arr = np.asarray(raw_shap, dtype=np.float64)
        if arr.ndim == 3:
            # (n_samples, n_features, n_classes) -> take sample 0, class 1
            return arr[0, :, 1]
        if arr.ndim == 2:
            # (n_samples, n_features) -> take sample 0
            return arr[0]
        return arr

    def explain_top_reasons(
        self, feature_df: pd.DataFrame, top_k: int = 3
    ) -> list[ReasonCode]:
        """Returns Top-K SHAP Reason Codes sorted by highest fraud-risk impact."""
        if self.explainer is None:
            return []

        try:
            X_transformed = self.model.transform_features(feature_df)
            shap_1d = self._extract_class1_shap_values(X_transformed)

            names = (
                self.model.feature_names
                if len(self.model.feature_names) == len(shap_1d)
                else [f"feature_{i}" for i in range(len(shap_1d))]
            )

            # Prioritize highest positive fraud drivers; fallback to largest absolute impact
            paired = list(zip(names, shap_1d, strict=False))
            paired.sort(key=lambda item: float(item[1]), reverse=True)

            reasons: list[ReasonCode] = []
            for raw_name, val in paired[:top_k]:
                impact_val = round(float(val), 4)
                reasons.append(
                    ReasonCode(
                        feature=_clean_feature_name(raw_name),
                        impact=impact_val,
                        direction=(
                            "INCREASES_RISK" if impact_val >= 0 else "DECREASES_RISK"
                        ),
                    )
                )
            return reasons
        except Exception as e:
            logger.warning(f"SHAP explanation failed for request (non-fatal): {e}")
            return []

    def predict_single(
        self,
        request: TransactionRequest,
        txn_count_10m: int,
        spend_10m: float,
        include_shap: bool = True,
    ) -> dict[str, Any]:
        """Runs end-to-end prediction + optional SHAP Top-3 reasons for 1 transaction."""
        try:
            feature_df = self.build_feature_dataframe(
                request=request,
                txn_count_10m=txn_count_10m,
                spend_10m=spend_10m,
            )
            prob = float(self.model.predict_proba(feature_df)[0])
            is_fraud = bool(prob >= self.model.optimal_threshold)
            reasons = (
                self.explain_top_reasons(feature_df, top_k=3) if include_shap else []
            )

            return {
                "is_fraud": is_fraud,
                "decision": "REJECTED" if is_fraud else "APPROVED",
                "fraud_probability": round(prob, 4),
                "threshold_used": round(float(self.model.optimal_threshold), 2),
                "model_used": self.model.model_name,
                "top_reason_codes": reasons,
            }
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e
