import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from fraud_mlops.constants import SCHEMA_FILE_PATH, TARGET_COLUMN
from fraud_mlops.entity.artifact_entity import (
    DataIngestionArtifact,
    ModelEvaluationArtifact,
    ModelTrainerArtifact,
)
from fraud_mlops.entity.config_entity import ModelEvaluationConfig
from fraud_mlops.entity.estimator import FraudDetectionModel
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger
from fraud_mlops.utils.main_utils import load_object, read_yaml_file, write_yaml_file


class ModelEvaluation:
    """
    Component 5: Evaluates the newly trained Challenger against the current
    production Champion on raw OOT test data using PR-AUC and INR Business Cost.
    """

    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
        model_evaluation_config: ModelEvaluationConfig,
    ) -> None:
        try:
            self.ingestion_artifact = data_ingestion_artifact
            self.trainer_artifact = model_trainer_artifact
            self.config = model_evaluation_config
            self.schema_config: dict[str, Any] = read_yaml_file(SCHEMA_FILE_PATH)
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def _evaluate_model_on_raw_test(
        self,
        model: FraudDetectionModel,
        X_test_raw: pd.DataFrame,
        y_test: np.ndarray,
    ) -> dict[str, float]:
        """Runs a FraudDetectionModel wrapper on raw test features and computes metrics."""
        probs = model.predict_proba(X_test_raw)
        preds = model.predict(X_test_raw)

        _, fp, fn, _ = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
        total_cost_inr = float(
            fn * self.config.fn_cost_inr + fp * self.config.fp_cost_inr
        )

        return {
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
            "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "optimal_threshold": round(float(model.optimal_threshold), 2),
            "false_negatives": int(fn),
            "false_positives": int(fp),
            "total_cost_inr": round(total_cost_inr, 2),
        }

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        """Compares Challenger vs Champion and writes evaluation_report.yaml."""
        try:
            logger.info("========== Starting Model Evaluation Component ==========")

            test_df = pd.read_csv(self.ingestion_artifact.test_file_path)
            drop_cols: list[str] = self.schema_config.get("drop_columns", [])
            cols_to_drop = [c for c in drop_cols if c in test_df.columns]

            X_test_raw = test_df.drop(columns=cols_to_drop + [TARGET_COLUMN])
            y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

            challenger_model: FraudDetectionModel = load_object(
                self.trainer_artifact.trained_model_file_path
            )
            challenger_metrics = self._evaluate_model_on_raw_test(
                challenger_model, X_test_raw, y_test
            )
            logger.info(
                f"Challenger [{challenger_model.model_name}] | "
                f"PR-AUC={challenger_metrics['pr_auc']:.4f} | "
                f"Total Loss=INR {challenger_metrics['total_cost_inr']:,.0f}"
            )

            champion_path = self.config.champion_model_path
            champion_metrics: dict[str, float] | None = None
            champion_pr_auc: float | None = None
            champion_cost_inr: float | None = None

            if not champion_path.exists():
                is_model_accepted = True
                decision_reason = (
                    "No existing Champion model found. Accepting Challenger as initial Champion."
                )
            else:
                champion_model: FraudDetectionModel = load_object(champion_path)
                champion_metrics = self._evaluate_model_on_raw_test(
                    champion_model, X_test_raw, y_test
                )
                champion_pr_auc = champion_metrics["pr_auc"]
                champion_cost_inr = champion_metrics["total_cost_inr"]

                logger.info(
                    f"Champion   [{champion_model.model_name}] | "
                    f"PR-AUC={champion_pr_auc:.4f} | "
                    f"Total Loss=INR {champion_cost_inr:,.0f}"
                )

                lower_cost_ok = (
                    challenger_metrics["total_cost_inr"] < champion_cost_inr
                    and challenger_metrics["pr_auc"] >= (champion_pr_auc - 0.01)
                )
                higher_pr_auc_ok = (
                    challenger_metrics["pr_auc"]
                    >= (champion_pr_auc + self.config.min_improvement)
                    and challenger_metrics["total_cost_inr"] <= champion_cost_inr
                )

                is_model_accepted = bool(lower_cost_ok or higher_pr_auc_ok)
                if is_model_accepted:
                    savings = champion_cost_inr - challenger_metrics["total_cost_inr"]
                    decision_reason = (
                        f"Challenger beat Champion (Cost Savings: INR {savings:,.0f}, "
                        f"PR-AUC Delta: {challenger_metrics['pr_auc'] - champion_pr_auc:+.4f})."
                    )
                else:
                    decision_reason = (
                        "Challenger did not outperform existing Champion on INR cost or PR-AUC gate. "
                        "Retaining current Champion."
                    )

            report: dict[str, Any] = {
                "is_model_accepted": is_model_accepted,
                "decision_reason": decision_reason,
                "challenger_model_name": challenger_model.model_name,
                "challenger_metrics": challenger_metrics,
                "champion_metrics": champion_metrics,
                "trained_model_path": str(self.trainer_artifact.trained_model_file_path),
                "champion_model_path": str(champion_path),
            }
            write_yaml_file(
                file_path=self.config.evaluation_report_file_path,
                content=report,
                replace=True,
            )

            artifact = ModelEvaluationArtifact(
                is_model_accepted=is_model_accepted,
                challenger_pr_auc=challenger_metrics["pr_auc"],
                champion_pr_auc=champion_pr_auc,
                challenger_cost_inr=challenger_metrics["total_cost_inr"],
                champion_cost_inr=champion_cost_inr,
                trained_model_path=self.trainer_artifact.trained_model_file_path,
                evaluation_report_file_path=self.config.evaluation_report_file_path,
            )
            logger.info(f"Evaluation Decision: {decision_reason}")
            logger.info(f"Model Evaluation Artifact: {artifact}")
            logger.info("========== Completed Model Evaluation Component ==========")
            return artifact
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e



#             HARD DISK (2 Alag Frozen Files)                       RAM (2 Zinda Independent Fighters)
#          ───────────────────────────────                       ──────────────────────────────────

#   artifacts/<aaj_ka_ts>/model_trainer/                         challenger_model (Object #1)
#   trained_model/model.joblib            ──► load_object() ──►  ├── prep_v2 (Aaj ka Scaler + OHE)
#   (Abhi 10 sec pehle bana!)                                    ├── LightGBM (Aaj ka calibrated model)
#                                                                └── threshold = 0.19

#   artifacts/champion_model/                                    champion_model (Object #2)
#   model.joblib                          ──► load_object() ──►  ├── prep_v1 (Purana Scaler + OHE)
#   (Pichhle run se live rakha tha!)                             ├── XGBoost (Purana calibrated model)
#                                                                └── threshold = 0.24
