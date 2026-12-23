import os
from pathlib import Path

# ==========================================================
# 1. DATABASE (MongoDB Atlas) & REDIS (Online Feature Store)
# ==========================================================
DATABASE_NAME: str = "fraud_detection_db"
COLLECTION_NAME: str = "transactions_raw"
AUDIT_COLLECTION_NAME: str = "prediction_audit_logs"
MONGODB_URL_KEY: str = "MONGODB_URL"

REDIS_HOST_KEY: str = "REDIS_HOST"
REDIS_PORT_KEY: str = "REDIS_PORT"
REDIS_DB_KEY: str = "REDIS_DB"
REDIS_VELOCITY_TTL_SECONDS: int = 600  # 10-minute sliding window

# ==========================================================
# 2. GENERAL PIPELINE & ARTIFACT CONSTANTS
# ==========================================================
PIPELINE_NAME: str = "fraud_mlops"
ARTIFACT_DIR: str = "artifacts"

TARGET_COLUMN: str = "is_fraud"
TIMESTAMP_COLUMN: str = "timestamp"
CARD_ID_COLUMN: str = "card_id"

FILE_NAME: str = "transactions.csv"
TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"

PREPROCESSING_OBJECT_FILE_NAME: str = "preprocessing.joblib"
MODEL_FILE_NAME: str = "model.joblib"

SCHEMA_FILE_PATH: Path = Path("config") / "schema.yaml"
PARAMS_FILE_PATH: Path = Path("params.yaml")
MONITORING_CONFIG_PATH: Path = Path("config") / "monitoring.yaml"

# ==========================================================
# 3. DATA INGESTION (Out-of-Time Split — No Random Leakage!)
# ==========================================================
DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR: str = "feature_store"
DATA_INGESTION_INGESTED_DIR: str = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO: float = 0.20  # Last 20% in time = Test

# ==========================================================
# 4. DATA VALIDATION (Data Contracts)
# ==========================================================
DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_REPORT_FILE_NAME: str = "validation_report.yaml"

# ==========================================================
# 5. DATA TRANSFORMATION
# ==========================================================
DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR: str = "transformed_object"

# ==========================================================
# 6. MODEL TRAINER & COST-SENSITIVE EVALUATION
# ==========================================================
MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_EXPECTED_PR_AUC: float = 0.65

MODEL_EVALUATION_DIR_NAME: str = "model_evaluation"
MODEL_EVALUATION_REPORT_FILE_NAME: str = "evaluation_report.yaml"
MODEL_EVALUATION_MIN_IMPROVEMENT: float = 0.01

# Business Cost Matrix (INR)
FALSE_NEGATIVE_COST_INR: float = 10000.0  # Missing a real fraud
FALSE_POSITIVE_COST_INR: float = 200.0    # Blocking a genuine customer

# ==========================================================
# 7. MODEL REGISTRY (MLflow / Local Champion) & DRIFT MONITOR
# ==========================================================
MLFLOW_TRACKING_URI_KEY: str = "MLFLOW_TRACKING_URI"
MLFLOW_EXPERIMENT_NAME: str = "autonomous_fraud_risk_detection"
CHAMPION_MODEL_DIR: Path = Path("artifacts") / "champion_model"

DRIFT_MONITOR_DIR_NAME: str = "drift_monitoring"
DRIFT_REPORT_HTML_NAME: str = "drift_report.html"
DRIFT_REPORT_JSON_NAME: str = "drift_report.json"
DRIFT_PSI_THRESHOLD: float = 0.20

# ==========================================================
# 8. FASTAPI SERVING
# ==========================================================
APP_HOST: str = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT: int = int(os.getenv("APP_PORT", "8000"))
