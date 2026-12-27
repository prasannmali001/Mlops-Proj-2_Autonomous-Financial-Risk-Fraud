import shutil
import sys

from fraud_mlops.entity.artifact_entity import (
    ModelEvaluationArtifact,
    ModelPusherArtifact,
)
from fraud_mlops.entity.config_entity import ModelPusherConfig
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger


class ModelPusher:
    """
    Component 6: Promotes an accepted Challenger model to the stable production
    Champion path (artifacts/champion_model/model.joblib).
    """

    def __init__(
        self,
        model_evaluation_artifact: ModelEvaluationArtifact,
        model_pusher_config: ModelPusherConfig,
    ) -> None:
        try:
            self.evaluation_artifact = model_evaluation_artifact
            self.config = model_pusher_config
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def initiate_model_pusher(self) -> ModelPusherArtifact:
        """Copies accepted Challenger to Champion path; skips if rejected."""
        try:
            logger.info("========== Starting Model Pusher Component ==========")

            if not self.evaluation_artifact.is_model_accepted:
                logger.info(
                    "Challenger was NOT accepted. Keeping existing Champion untouched."
                )
                artifact = ModelPusherArtifact(
                    champion_model_path=self.config.champion_model_path,
                    is_promoted=False,
                )
                logger.info("========== Completed Model Pusher Component ==========")
                return artifact

            self.config.champion_model_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                src=self.evaluation_artifact.trained_model_path,
                dst=self.config.champion_model_path,
            )

            logger.info(
                f"Promoted Challenger -> Champion at: {self.config.champion_model_path}"
            )
            artifact = ModelPusherArtifact(
                champion_model_path=self.config.champion_model_path,
                is_promoted=True,
            )
            logger.info(f"Model Pusher Artifact: {artifact}")
            logger.info("========== Completed Model Pusher Component ==========")
            return artifact
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e
