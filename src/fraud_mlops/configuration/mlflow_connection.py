import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

from fraud_mlops.constants import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI_KEY,
    PARAMS_FILE_PATH,
)
from fraud_mlops.entity.artifact_entity import (
    DataValidationArtifact,
    ModelEvaluationArtifact,
    ModelPusherArtifact,
    ModelTrainerArtifact,
)
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger
from fraud_mlops.utils.main_utils import load_object, read_yaml_file

load_dotenv()

REGISTERED_MODEL_NAME = "AutonomousFraudDetector"

SKOPS_TRUSTED_TYPES: list[str] = [
    "fraud_mlops.entity.estimator.FraudDetectionModel",
    "numpy.dtype",
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "collections.OrderedDict",
]


def configure_mlflow() -> str:
    """
    Configures MLflow tracking URI (DagsHub/Local MLflow server or ./mlruns fallback)
    and sets the active experiment.
    """
    try:
        tracking_uri = os.getenv(MLFLOW_TRACKING_URI_KEY, "").strip()
        if not tracking_uri:
            tracking_uri = "file:./mlruns"
            logger.warning(
                "MLFLOW_TRACKING_URI not set in .env. Falling back to local ./mlruns"
            )

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        logger.info(
            f"MLflow configured | URI={tracking_uri} | Experiment={MLFLOW_EXPERIMENT_NAME}"
        )
        return tracking_uri
    except Exception as e:
        raise FraudMLOpsException(e, sys) from e


def _flatten_params(params: dict[str, Any], parent_key: str = "") -> dict[str, Any]:
    """Flattens nested params.yaml dict into key.subkey pairs for MLflow logging."""
    flat: dict[str, Any] = {}
    for key, value in params.items():
        new_key = f"{parent_key}.{key}" if parent_key else str(key)
        if isinstance(value, dict):
            flat.update(_flatten_params(value, new_key))
        else:
            flat[new_key] = value
    return flat


def log_training_run_to_mlflow(
    run_name: str,
    validation_artifact: DataValidationArtifact,
    trainer_artifact: ModelTrainerArtifact,
    evaluation_artifact: ModelEvaluationArtifact,
    pusher_artifact: ModelPusherArtifact,
) -> str:
    """
    Logs params, metrics, YAML reports, and registers the trained FraudDetectionModel
    into MLflow Model Registry using pickle-free skops serialization.
    """
    try:
        configure_mlflow()
        params = read_yaml_file(PARAMS_FILE_PATH)
        flat_params = _flatten_params(params)
        flat_params["best_model_name"] = trainer_artifact.best_model_name

        metrics = trainer_artifact.metric_artifact

        with mlflow.start_run(run_name=run_name) as active_run:
            run_id = str(active_run.info.run_id)

            # 1. Log Hyperparameters & Configs
            mlflow.log_params(flat_params)

            # 2. Log ML + Business INR Metrics
            mlflow.log_metrics(
                {
                    "pr_auc": metrics.pr_auc,
                    "roc_auc": metrics.roc_auc,
                    "f1_score": metrics.f1_score,
                    "precision": metrics.precision,
                    "recall": metrics.recall,
                    "optimal_threshold": metrics.optimal_threshold,
                    "total_cost_inr": metrics.total_cost_inr,
                    "challenger_eval_pr_auc": evaluation_artifact.challenger_pr_auc,
                    "challenger_eval_cost_inr": evaluation_artifact.challenger_cost_inr,
                    "is_model_accepted": int(evaluation_artifact.is_model_accepted),
                    "is_promoted": int(pusher_artifact.is_promoted),
                }
            )

            # 3. Log Audit Reports (YAML)
            if Path(validation_artifact.validation_report_file_path).exists():
                mlflow.log_artifact(
                    str(validation_artifact.validation_report_file_path),
                    artifact_path="reports",
                )
            if Path(evaluation_artifact.evaluation_report_file_path).exists():
                mlflow.log_artifact(
                    str(evaluation_artifact.evaluation_report_file_path),
                    artifact_path="reports",
                )

            # 4. Log & Register Model in MLflow Model Registry (Pickle-free skops)
            fraud_model = load_object(trainer_artifact.trained_model_file_path)
            mlflow.sklearn.log_model(
                sk_model=fraud_model,
                name="fraud_model",
                serialization_format="skops",
                skops_trusted_types=SKOPS_TRUSTED_TYPES,
                registered_model_name=REGISTERED_MODEL_NAME,
            )

            # 5. Tag Run & Set Champion Alias if Promoted
            mlflow.set_tags(
                {
                    "model_family": trainer_artifact.best_model_name,
                    "promoted_to_champion": str(pusher_artifact.is_promoted),
                    "split_strategy": "out_of_time_80_20",
                }
            )

            if pusher_artifact.is_promoted:
                try:
                    client = MlflowClient()
                    versions = client.search_model_versions(
                        f"name='{REGISTERED_MODEL_NAME}'"
                    )
                    matching = [v for v in versions if v.run_id == run_id]
                    if matching:
                        latest_version = matching[0].version
                        client.set_registered_model_alias(
                            name=REGISTERED_MODEL_NAME,
                            alias="champion",
                            version=latest_version,
                        )
                        logger.info(
                            f"MLflow Registry: Set alias '@champion' -> "
                            f"{REGISTERED_MODEL_NAME} v{latest_version}"
                        )
                except Exception as alias_err:
                    logger.warning(
                        f"Could not set MLflow '@champion' alias (non-fatal): {alias_err}"
                    )

            logger.info(f"MLflow Run logged successfully | run_id={run_id}")
            return run_id
    except Exception as e:
        raise FraudMLOpsException(e, sys) from e 
