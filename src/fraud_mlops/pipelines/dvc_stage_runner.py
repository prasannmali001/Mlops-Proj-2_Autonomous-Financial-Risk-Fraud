# [dvc.yaml]  (User runs: dvc repro)
#                                 │
#         ┌───────────────────────┼───────────────────────────────┐
#         │ Process 1             │ Process 2                     │ Process 3
#         ▼                       ▼                               ▼
#   --stage ingest_and_validate   --stage transform               --stage train_and_evaluate
#         │                       │                               │
#         ▼                       ▼                               ▼
#   run_ingest_and_validate()     run_transform()                 run_train_and_evaluate()
#    ├── DataIngestion             ├── Rebuilds ing_art &          ├── Rebuilds ing_art,
#    └── DataValidation            │   val_art from disk           │   val_art & trf_art
#         │                        │   (validation_report.yaml)    │   (loads feature_names
#         │                        └── DataTransformation          │    from preprocessing.joblib)
#         ▼                               │                        ├── ModelTrainer
#   [DISK: artifacts/dvc_pipeline/]       ▼                        ├── ModelEvaluation
#    • data_ingestion/train.csv     [DISK: artifacts/dvc_pipeline/]├── ModelPusher ──► champion_model/
#    • data_ingestion/test.csv       • data_transformation/        └── log_training_run_to_mlflow()
#    • data_validation/                ├── train.npy, test.npy                         │
#      validation_report.yaml          └── preprocessing.joblib                        ▼
#                                                                            [MLflow UI + Registry]


import argparse
import sys
from pathlib import Path

from fraud_mlops.components.data_ingestion import DataIngestion
from fraud_mlops.components.data_transformation import DataTransformation
from fraud_mlops.components.data_validation import DataValidation
from fraud_mlops.components.model_evaluation import ModelEvaluation
from fraud_mlops.components.model_pusher import ModelPusher
from fraud_mlops.components.model_trainer import ModelTrainer
from fraud_mlops.configuration.mlflow_connection import log_training_run_to_mlflow
from fraud_mlops.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
)
from fraud_mlops.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelEvaluationConfig,
    ModelPusherConfig,
    ModelTrainerConfig,
    TrainingPipelineConfig,
)
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger
from fraud_mlops.utils.main_utils import load_object, read_yaml_file

DVC_ARTIFACT_DIR = Path("artifacts") / "dvc_pipeline"


def _get_dvc_pipeline_config() -> TrainingPipelineConfig:
    """Returns a deterministic TrainingPipelineConfig for DVC caching."""
    return TrainingPipelineConfig(artifact_dir=DVC_ARTIFACT_DIR, timestamp="dvc_pipeline")


def run_ingest_and_validate() -> None:
    """DVC Stage 1: Pulls data from MongoDB Atlas, runs OOT split + Pandera gate."""
    pipe_cfg = _get_dvc_pipeline_config()
    ing_art = DataIngestion(DataIngestionConfig(pipe_cfg)).initiate_data_ingestion()
    val_art = DataValidation(
        ing_art, DataValidationConfig(pipe_cfg)
    ).initiate_data_validation()

    if not val_art.validation_status:
        raise ValueError(f"Stage 1 failed Pandera Data Contract: {val_art.message}")
    logger.info("DVC Stage 1 (ingest_and_validate) completed cleanly.")


def run_transform() -> None:
    """DVC Stage 2: Runs RobustScaler + OneHotEncoder and saves .npy + preprocessing.joblib."""
    pipe_cfg = _get_dvc_pipeline_config()
    ing_cfg = DataIngestionConfig(pipe_cfg)
    val_cfg = DataValidationConfig(pipe_cfg)

    report = read_yaml_file(val_cfg.validation_report_file_path)
    ing_art = DataIngestionArtifact(
        trained_file_path=ing_cfg.training_file_path,
        test_file_path=ing_cfg.testing_file_path,
        train_rows=int(report.get("train_rows", 0)),
        test_rows=int(report.get("test_rows", 0)),
    )
    val_art = DataValidationArtifact(
        validation_status=bool(report.get("validation_status", False)),
        message=str(report.get("message", "")),
        validation_report_file_path=val_cfg.validation_report_file_path,
    )

    DataTransformation(
        ing_art, val_art, DataTransformationConfig(pipe_cfg)
    ).initiate_data_transformation()
    logger.info("DVC Stage 2 (transform) completed cleanly.")


def run_train_and_evaluate() -> None:
    """DVC Stage 3: Trains multi-model, calibrates, judges Champion vs Challenger, logs MLflow."""
    pipe_cfg = _get_dvc_pipeline_config()
    ing_cfg = DataIngestionConfig(pipe_cfg)
    val_cfg = DataValidationConfig(pipe_cfg)
    trf_cfg = DataTransformationConfig(pipe_cfg)

    report = read_yaml_file(val_cfg.validation_report_file_path)
    preprocessor = load_object(trf_cfg.transformed_object_file_path)
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

    ing_art = DataIngestionArtifact(
        trained_file_path=ing_cfg.training_file_path,
        test_file_path=ing_cfg.testing_file_path,
        train_rows=int(report.get("train_rows", 0)),
        test_rows=int(report.get("test_rows", 0)),
    )
    val_art = DataValidationArtifact(
        validation_status=bool(report.get("validation_status", False)),
        message=str(report.get("message", "")),
        validation_report_file_path=val_cfg.validation_report_file_path,
    )
    trf_art = DataTransformationArtifact(
        transformed_object_file_path=trf_cfg.transformed_object_file_path,
        transformed_train_file_path=trf_cfg.transformed_train_file_path,
        transformed_test_file_path=trf_cfg.transformed_test_file_path,
        feature_names=feature_names,
    )

    trn_art = ModelTrainer(trf_art, ModelTrainerConfig(pipe_cfg)).initiate_model_trainer()
    eval_art = ModelEvaluation(
        ing_art, trn_art, ModelEvaluationConfig(pipe_cfg)
    ).initiate_model_evaluation()
    push_art = ModelPusher(eval_art, ModelPusherConfig()).initiate_model_pusher()

    run_id = log_training_run_to_mlflow(
        run_name="dvc_repro_run",
        validation_artifact=val_art,
        trainer_artifact=trn_art,
        evaluation_artifact=eval_art,
        pusher_artifact=push_art,
    )
    logger.info(
        f"DVC Stage 3 (train_and_evaluate) completed | Promoted={push_art.is_promoted} | MLflow run_id={run_id}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="DVC stage runner for Fraud MLOps pipeline.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["ingest_and_validate", "transform", "train_and_evaluate"],
        help="Pipeline stage to execute.",
    )
    args = parser.parse_args()

    try:
        if args.stage == "ingest_and_validate":
            run_ingest_and_validate()
        elif args.stage == "transform":
            run_transform()
        elif args.stage == "train_and_evaluate":
            run_train_and_evaluate()
    except Exception as e:
        raise FraudMLOpsException(e, sys) from e


if __name__ == "__main__":
    main()
