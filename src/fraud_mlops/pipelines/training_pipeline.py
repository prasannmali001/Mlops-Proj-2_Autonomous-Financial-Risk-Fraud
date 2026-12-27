# TrainingPipelineConfig()
#               (artifact_dir = artifacts/<timestamp>)
#                                 │
#         ┌───────────────────────┼───────────────────────┬───────────────────────┐
#         │                       │                       │                       │
#         ▼                       ▼                       ▼                       ▼
# [1. DataIngestion]      [2. DataValidation]     [3. DataTransformation] [4. ModelTrainer]
#         │                       ▲                       ▲                       ▲
#         │ ingestion_artifact    │                       │                       │
#         ├───────────────────────┘                       │                       │
#         ├───────────────────────────────────────────────┤                       │
#         │                                               │                       │
#         │        validation_artifact                    │                       │
#         │        └──────────────────────────────────────┘                       │
#         │                                               │                       │
#         │                         transformation_artifact                       │
#         │                         └─────────────────────────────────────────────┤
#         │                                                                       │
#         │  (Raw test.csv!)                                (Challenger .joblib)  │
#         └──────────────────────────────┐  ┌─────────────────────────────────────┘
#                                        ▼  ▼
#                                [5. ModelEvaluation] ◄── TrainingPipelineConfig()
#                                        │
#                                        │ evaluation_artifact (is_model_accepted: T/F)
#                                        ▼
#                                [6. ModelPusher]     ◄── ModelPusherConfig() (Fixed path!)
#                                        │
#                                        ▼
#                               ModelPusherArtifact
#                        (is_promoted=True/False, champion_model_path)



import sys

from fraud_mlops.components.data_ingestion import DataIngestion
from fraud_mlops.components.data_transformation import DataTransformation
from fraud_mlops.components.data_validation import DataValidation
from fraud_mlops.components.model_evaluation import ModelEvaluation
from fraud_mlops.components.model_pusher import ModelPusher
from fraud_mlops.components.model_trainer import ModelTrainer
from fraud_mlops.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
    ModelEvaluationArtifact,
    ModelPusherArtifact,
    ModelTrainerArtifact,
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
from fraud_mlops.configuration.mlflow_connection import log_training_run_to_mlflow

class TrainPipeline:
    """Orchestrates the end-to-end 6-stage Fraud Detection training pipeline."""

    def __init__(self) -> None:
        self.training_pipeline_config = TrainingPipelineConfig()

    def start_data_ingestion(self) -> DataIngestionArtifact:
        try:
            config = DataIngestionConfig(self.training_pipeline_config)
            return DataIngestion(config).initiate_data_ingestion()
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def start_data_validation(
        self, data_ingestion_artifact: DataIngestionArtifact
    ) -> DataValidationArtifact:
        try:
            config = DataValidationConfig(self.training_pipeline_config)
            return DataValidation(
                data_ingestion_artifact, config
            ).initiate_data_validation()
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def start_data_transformation(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_artifact: DataValidationArtifact,
    ) -> DataTransformationArtifact:
        try:
            config = DataTransformationConfig(self.training_pipeline_config)
            return DataTransformation(
                data_ingestion_artifact, data_validation_artifact, config
            ).initiate_data_transformation()
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def start_model_trainer(
        self, data_transformation_artifact: DataTransformationArtifact
    ) -> ModelTrainerArtifact:
        try:
            config = ModelTrainerConfig(self.training_pipeline_config)
            return ModelTrainer(
                data_transformation_artifact, config
            ).initiate_model_trainer()
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def start_model_evaluation(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
    ) -> ModelEvaluationArtifact:
        try:
            config = ModelEvaluationConfig(self.training_pipeline_config)
            return ModelEvaluation(
                data_ingestion_artifact, model_trainer_artifact, config
            ).initiate_model_evaluation()
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def start_model_pusher(
        self, model_evaluation_artifact: ModelEvaluationArtifact
    ) -> ModelPusherArtifact:
        try:
            config = ModelPusherConfig()
            return ModelPusher(
                model_evaluation_artifact, config
            ).initiate_model_pusher()
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def run_pipeline(self) -> ModelPusherArtifact:
        """Executes Steps 1 -> 6 in sequence with validation & evaluation gates."""
        try:
            logger.info("================ STARTING FRAUD TRAINING PIPELINE ================")

            ingestion_artifact = self.start_data_ingestion()
            validation_artifact = self.start_data_validation(ingestion_artifact)
            transformation_artifact = self.start_data_transformation(
                ingestion_artifact, validation_artifact
            )
            trainer_artifact = self.start_model_trainer(transformation_artifact)
            evaluation_artifact = self.start_model_evaluation(
                ingestion_artifact, trainer_artifact
            )
            pusher_artifact = self.start_model_pusher(evaluation_artifact)
            
            run_id = log_training_run_to_mlflow(
                run_name=f"fraud_train_{self.training_pipeline_config.timestamp}",
                validation_artifact=validation_artifact,
                trainer_artifact=trainer_artifact,
                evaluation_artifact=evaluation_artifact,
                pusher_artifact=pusher_artifact,
            )
            logger.info(f"Tracked pipeline run in MLflow | run_id={run_id}") 

            logger.info(
                f"================ PIPELINE FINISHED | Promoted={pusher_artifact.is_promoted} "
                f"| Champion={pusher_artifact.champion_model_path} ================"
            )
            return pusher_artifact
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e


if __name__ == "__main__":
    TrainPipeline().run_pipeline()
