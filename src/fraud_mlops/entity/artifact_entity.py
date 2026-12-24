from dataclasses import dataclass
from pathlib import Path


@dataclass
class DataIngestionArtifact:
    trained_file_path: Path
    test_file_path: Path
    train_rows: int
    test_rows: int


@dataclass
class DataValidationArtifact:
    validation_status: bool
    message: str
    validation_report_file_path: Path


@dataclass
class DataTransformationArtifact:
    transformed_object_file_path: Path
    transformed_train_file_path: Path
    transformed_test_file_path: Path
    feature_names: list[str]


@dataclass
class ClassificationMetricArtifact:
    pr_auc: float
    roc_auc: float
    f1_score: float
    precision: float
    recall: float
    optimal_threshold: float
    total_cost_inr: float


@dataclass
class ModelTrainerArtifact:
    trained_model_file_path: Path
    best_model_name: str
    metric_artifact: ClassificationMetricArtifact


@dataclass
class ModelEvaluationArtifact:
    is_model_accepted: bool
    challenger_pr_auc: float
    champion_pr_auc: float | None
    challenger_cost_inr: float
    champion_cost_inr: float | None
    trained_model_path: Path
    evaluation_report_file_path: Path


@dataclass
class ModelPusherArtifact:
    champion_model_path: Path
    is_promoted: bool


@dataclass
class DriftMonitorArtifact:
    drift_detected: bool
    drifted_feature_share: float
    drift_report_html_path: Path
    drift_report_json_path: Path
