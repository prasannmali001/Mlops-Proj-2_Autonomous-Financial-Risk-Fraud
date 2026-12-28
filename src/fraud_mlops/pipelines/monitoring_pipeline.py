import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_mlops.components.data_drift_monitor import DataDriftMonitor
from fraud_mlops.configuration.db_connection import MongoDBClient
from fraud_mlops.constants import AUDIT_COLLECTION_NAME, MONITORING_CONFIG_PATH
from fraud_mlops.entity.artifact_entity import DriftMonitorArtifact
from fraud_mlops.entity.config_entity import DriftMonitorConfig, TrainingPipelineConfig
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger
from fraud_mlops.pipelines.training_pipeline import TrainPipeline
from fraud_mlops.utils.main_utils import read_yaml_file


class MonitoringPipeline:
    """
    Autonomous Drift Monitoring & Self-Healing Pipeline:
    1. Loads Reference (train.csv) & Current (MongoDB audit logs or fallback batch).
    2. Runs Evidently AI + PSI DataDriftMonitor.
    3. If Severe Drift is detected (and auto_retrain=True), triggers TrainPipeline().
    """

    def __init__(self) -> None:
        self.pipeline_config = TrainingPipelineConfig()
        self.monitoring_cfg: dict[str, Any] = read_yaml_file(MONITORING_CONFIG_PATH)

    def _load_reference_data(self) -> pd.DataFrame:
        ref_path = Path(
            self.monitoring_cfg["drift_monitoring"]["reference_data_path"]
        )
        if not ref_path.exists():
            raise FileNotFoundError(
                f"Reference dataset not found at {ref_path}. Run `dvc repro` first."
            )
        return pd.read_csv(ref_path)

    def _load_current_data(self) -> pd.DataFrame:
        """Pulls live serving features from MongoDB audit logs; falls back to test.csv."""
        min_rows = int(
            self.monitoring_cfg["drift_monitoring"].get("min_audit_rows", 100)
        )
        try:
            mongo_client = MongoDBClient()
            collection = mongo_client.database[AUDIT_COLLECTION_NAME]
            docs = list(collection.find({}, {"_id": 0, "features": 1}).limit(5000))
            if len(docs) >= min_rows:
                logger.info(
                    f"Loaded {len(docs)} live production records from MongoDB '{AUDIT_COLLECTION_NAME}'."
                )
                return pd.DataFrame([d["features"] for d in docs if "features" in d])
            logger.info(
                f"MongoDB audit logs ({len(docs)}) < min_audit_rows ({min_rows}). "
                "Using fallback test batch for drift check."
            )
        except Exception as err:
            logger.warning(f"MongoDB audit read skipped ({err}). Using fallback batch.")

        fallback_path = Path(
            self.monitoring_cfg["drift_monitoring"]["fallback_current_data_path"]
        )
        return pd.read_csv(fallback_path)

    @staticmethod
    def _inject_diwali_sale_drift(df: pd.DataFrame) -> pd.DataFrame:
        """Simulates severe production distribution shift (3.5x amounts + velocity spike)."""
        drifted = df.copy()
        rng = np.random.default_rng(42)
        drifted["amount"] = np.round(drifted["amount"] * 3.5, 2)
        drifted["amount_to_avg_ratio"] = np.round(
            drifted["amount"] / np.maximum(drifted["user_avg_amount"], 1.0), 4
        )
        drifted["txn_count_10m"] = drifted["txn_count_10m"] + rng.integers(
            4, 10, size=len(drifted)
        )
        drifted["spend_10m"] = np.round(drifted["spend_10m"] * 4.0, 2)
        drifted["distance_from_home_km"] = np.round(
            drifted["distance_from_home_km"] * 2.8 + 40.0, 2
        )
        logger.warning("Injected simulated Diwali-Sale severe drift into current batch!")
        return drifted

    def run_monitoring(
        self,
        simulate_drift: bool = False,
        auto_retrain: bool = False,
    ) -> DriftMonitorArtifact:
        try:
            logger.info("================ STARTING DRIFT MONITORING PIPELINE ================")
            reference_df = self._load_reference_data()
            current_df = self._load_current_data()

            if simulate_drift:
                current_df = self._inject_diwali_sale_drift(current_df)

            drift_cfg = DriftMonitorConfig(self.pipeline_config)
            drift_artifact = DataDriftMonitor(drift_cfg).initiate_drift_monitoring(
                reference_df=reference_df,
                current_df=current_df,
            )

            if drift_artifact.drift_detected:
                logger.warning(
                    f"SEVERE DRIFT ALERT! Drifted Share = {drift_artifact.drifted_feature_share:.2%}"
                )
                if auto_retrain:
                    logger.info(
                        "Autonomous Self-Healing ENABLED -> Triggering TrainPipeline()..."
                    )
                    pusher_art = TrainPipeline().run_pipeline()
                    logger.info(
                        f"Self-Healing Retrain Complete | Promoted={pusher_art.is_promoted}"
                    )
                else:
                    logger.info(
                        "Auto-retrain is OFF (dry-run). Pass --auto-retrain to trigger retraining."
                    )
            else:
                logger.info(
                    "System Healthy: No significant data drift detected. Retraining not needed."
                )

            logger.info("================ MONITORING PIPELINE FINISHED ================")
            return drift_artifact
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Evidently AI Drift Monitoring & Optional Autonomous Retraining."
    )
    parser.add_argument(
        "--simulate-drift",
        action="store_true",
        help="Inject synthetic Diwali-Sale drift to test alert & self-healing flow.",
    )
    parser.add_argument(
        "--auto-retrain",
        action="store_true",
        help="Automatically trigger TrainPipeline() if severe drift is detected.",
    )
    args = parser.parse_args()
    MonitoringPipeline().run_monitoring(
        simulate_drift=args.simulate_drift,
        auto_retrain=args.auto_retrain,
    )


if __name__ == "__main__":
    main()
