import sys
from typing import Any

import numpy as np
import pandas as pd

from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger


class FraudDetectionModel:
    """
    Production model wrapper bundling preprocessor + calibrated classifier +
    cost-optimal threshold + feature names to prevent Training-Serving Skew.
    """

    def __init__(
        self,
        preprocessing_object: Any,
        trained_model_object: Any,
        optimal_threshold: float = 0.5,
        feature_names: list[str] | None = None,
        model_name: str = "unknown",
    ) -> None:
        self.preprocessing_object = preprocessing_object
        self.trained_model_object = trained_model_object
        self.optimal_threshold = float(optimal_threshold)
        self.feature_names = feature_names or []
        self.model_name = model_name

    def transform_features(self, dataframe: pd.DataFrame) -> np.ndarray:
        """Safely applies the fitted preprocessor to raw input dataframe."""
        try:
            transformed = self.preprocessing_object.transform(dataframe)
            return np.asarray(transformed)
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def predict_proba(self, dataframe: pd.DataFrame) -> np.ndarray:
        """Returns calibrated fraud probabilities (class 1) for each row."""
        try:
            transformed_features = self.transform_features(dataframe)
            probs = self.trained_model_object.predict_proba(transformed_features)[:, 1]
            return np.asarray(probs, dtype=np.float64)
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def predict(
        self, dataframe: pd.DataFrame, threshold: float | None = None
    ) -> np.ndarray:
        """Returns binary fraud predictions (0/1) using cost-optimal threshold."""
        try:
            active_threshold = (
                self.optimal_threshold if threshold is None else float(threshold)
            )
            probs = self.predict_proba(dataframe)
            preds = (probs >= active_threshold).astype(np.int64)
            logger.info(
                f"Predicted {len(preds)} rows using {self.model_name} "
                f"(threshold={active_threshold:.2f}, flagged={int(preds.sum())})"
            )
            return preds
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def __repr__(self) -> str:
        return (
            f"FraudDetectionModel(model_name={self.model_name!r}, "
            f"optimal_threshold={self.optimal_threshold:.2f}, "
            f"n_features={len(self.feature_names)})"
        )
