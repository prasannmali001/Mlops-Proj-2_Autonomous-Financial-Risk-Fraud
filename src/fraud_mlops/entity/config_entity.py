from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fraud_mlops.constants import (
    ARTIFACT_DIR,
    CHAMPION_MODEL_DIR,
    COLLECTION_NAME,
    DATA_INGESTION_DIR_NAME,
    DATA_INGESTION_FEATURE_STORE_DIR,
    DATA_INGESTION_INGESTED_DIR,
    DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO,
    DATA_TRANSFORMATION_DIR_NAME,
    DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
    DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR,
    DATA_VALIDATION_DIR_NAME,
    DATA_VALIDATION_REPORT_FILE_NAME,
    DRIFT_MONITOR_DIR_NAME,
    DRIFT_PSI_THRESHOLD,
    DRIFT_REPORT_HTML_NAME,
    DRIFT_REPORT_JSON_NAME,
    FALSE_NEGATIVE_COST_INR,
    FALSE_POSITIVE_COST_INR,
    FILE_NAME,
    MODEL_EVALUATION_DIR_NAME,
    MODEL_EVALUATION_MIN_IMPROVEMENT,
    MODEL_EVALUATION_REPORT_FILE_NAME,
    MODEL_FILE_NAME,
    MODEL_TRAINER_DIR_NAME,
    MODEL_TRAINER_EXPECTED_PR_AUC,
    MODEL_TRAINER_TRAINED_MODEL_DIR,
    PIPELINE_NAME,
    PREPROCESSING_OBJECT_FILE_NAME,
    TEST_FILE_NAME,
    TRAIN_FILE_NAME,
)

TIMESTAMP: str = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")


@dataclass
class TrainingPipelineConfig:
    pipeline_name: str = PIPELINE_NAME
    artifact_dir: Path = field(default_factory=lambda: Path(ARTIFACT_DIR) / TIMESTAMP)
    timestamp: str = TIMESTAMP


@dataclass
class DataIngestionConfig:
    training_pipeline_config: TrainingPipelineConfig = field(
        default_factory=TrainingPipelineConfig
    )
    data_ingestion_dir: Path = field(init=False)
    feature_store_file_path: Path = field(init=False)
    training_file_path: Path = field(init=False)
    testing_file_path: Path = field(init=False)
    train_test_split_ratio: float = DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO
    collection_name: str = COLLECTION_NAME

    def __post_init__(self) -> None:
        self.data_ingestion_dir = (
            self.training_pipeline_config.artifact_dir / DATA_INGESTION_DIR_NAME
        )
        self.feature_store_file_path = (
            self.data_ingestion_dir / DATA_INGESTION_FEATURE_STORE_DIR / FILE_NAME
        )
        self.training_file_path = (
            self.data_ingestion_dir / DATA_INGESTION_INGESTED_DIR / TRAIN_FILE_NAME
        )
        self.testing_file_path = (
            self.data_ingestion_dir / DATA_INGESTION_INGESTED_DIR / TEST_FILE_NAME
        )


@dataclass
class DataValidationConfig:
    training_pipeline_config: TrainingPipelineConfig = field(
        default_factory=TrainingPipelineConfig
    )
    data_validation_dir: Path = field(init=False)
    validation_report_file_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.data_validation_dir = (
            self.training_pipeline_config.artifact_dir / DATA_VALIDATION_DIR_NAME
        )
        self.validation_report_file_path = (
            self.data_validation_dir / DATA_VALIDATION_REPORT_FILE_NAME
        )


@dataclass
class DataTransformationConfig:
    training_pipeline_config: TrainingPipelineConfig = field(
        default_factory=TrainingPipelineConfig
    )
    data_transformation_dir: Path = field(init=False)
    transformed_train_file_path: Path = field(init=False)
    transformed_test_file_path: Path = field(init=False)
    transformed_object_file_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.data_transformation_dir = (
            self.training_pipeline_config.artifact_dir / DATA_TRANSFORMATION_DIR_NAME
        )
        self.transformed_train_file_path = (
            self.data_transformation_dir
            / DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR
            / TRAIN_FILE_NAME.replace(".csv", ".npy")
        )
        self.transformed_test_file_path = (
            self.data_transformation_dir
            / DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR
            / TEST_FILE_NAME.replace(".csv", ".npy")
        )
        self.transformed_object_file_path = (
            self.data_transformation_dir
            / DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR
            / PREPROCESSING_OBJECT_FILE_NAME
        )


@dataclass
class ModelTrainerConfig:
    training_pipeline_config: TrainingPipelineConfig = field(
        default_factory=TrainingPipelineConfig
    )
    model_trainer_dir: Path = field(init=False)
    trained_model_file_path: Path = field(init=False)
    expected_pr_auc: float = MODEL_TRAINER_EXPECTED_PR_AUC

    def __post_init__(self) -> None:
        self.model_trainer_dir = (
            self.training_pipeline_config.artifact_dir / MODEL_TRAINER_DIR_NAME
        )
        self.trained_model_file_path = (
            self.model_trainer_dir / MODEL_TRAINER_TRAINED_MODEL_DIR / MODEL_FILE_NAME
        )


@dataclass
class ModelEvaluationConfig:
    training_pipeline_config: TrainingPipelineConfig = field(
        default_factory=TrainingPipelineConfig
    )
    model_evaluation_dir: Path = field(init=False)
    evaluation_report_file_path: Path = field(init=False)
    champion_model_path: Path = field(init=False)
    min_improvement: float = MODEL_EVALUATION_MIN_IMPROVEMENT
    fn_cost_inr: float = FALSE_NEGATIVE_COST_INR
    fp_cost_inr: float = FALSE_POSITIVE_COST_INR

    def __post_init__(self) -> None:
        self.model_evaluation_dir = (
            self.training_pipeline_config.artifact_dir / MODEL_EVALUATION_DIR_NAME
        )
        self.evaluation_report_file_path = (
            self.model_evaluation_dir / MODEL_EVALUATION_REPORT_FILE_NAME
        )
        self.champion_model_path = CHAMPION_MODEL_DIR / MODEL_FILE_NAME


@dataclass
class ModelPusherConfig:
    champion_model_dir: Path = CHAMPION_MODEL_DIR
    champion_model_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.champion_model_path = self.champion_model_dir / MODEL_FILE_NAME


@dataclass
class DriftMonitorConfig:
    training_pipeline_config: TrainingPipelineConfig = field(
        default_factory=TrainingPipelineConfig
    )
    drift_monitor_dir: Path = field(init=False)
    drift_report_html_path: Path = field(init=False)
    drift_report_json_path: Path = field(init=False)
    psi_threshold: float = DRIFT_PSI_THRESHOLD

    def __post_init__(self) -> None:
        self.drift_monitor_dir = (
            self.training_pipeline_config.artifact_dir / DRIFT_MONITOR_DIR_NAME
        )
        self.drift_report_html_path = self.drift_monitor_dir / DRIFT_REPORT_HTML_NAME
        self.drift_report_json_path = self.drift_monitor_dir / DRIFT_REPORT_JSON_NAME
