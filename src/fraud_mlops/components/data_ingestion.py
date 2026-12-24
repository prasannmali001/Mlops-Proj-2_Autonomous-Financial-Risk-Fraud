import sys

import pandas as pd

from fraud_mlops.configuration.db_connection import MongoDBClient
from fraud_mlops.constants import TARGET_COLUMN, TIMESTAMP_COLUMN
from fraud_mlops.entity.artifact_entity import DataIngestionArtifact
from fraud_mlops.entity.config_entity import DataIngestionConfig
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger


class DataIngestion:
    """
    Component 1: Extracts raw transactions from MongoDB Atlas and performs
    a strict Out-of-Time (OOT) chronological split to prevent data leakage.
    """

    def __init__(self, data_ingestion_config: DataIngestionConfig) -> None:
        try:
            self.config = data_ingestion_config
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def export_data_into_feature_store(self) -> pd.DataFrame:
        """Pulls all records from MongoDB Atlas and saves a raw snapshot CSV."""
        try:
            logger.info(
                f"Exporting records from MongoDB collection: {self.config.collection_name}"
            )
            mongo_client = MongoDBClient()
            collection = mongo_client.database[self.config.collection_name]

            records = list(collection.find())
            if not records:
                raise ValueError(
                    f"Collection '{self.config.collection_name}' is empty. "
                    "Run scripts/seed_mongodb.py first."
                )

            df = pd.DataFrame(records)
            if "_id" in df.columns:
                df = df.drop(columns=["_id"])

            feature_store_path = self.config.feature_store_file_path
            feature_store_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(feature_store_path, index=False)

            logger.info(
                f"Saved feature store snapshot at {feature_store_path} | shape={df.shape}"
            )
            return df
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def split_data_out_of_time(self, dataframe: pd.DataFrame) -> tuple[int, int]:
        """
        Splits data chronologically by TIMESTAMP_COLUMN:
        - Oldest (1 - test_ratio)% -> train.csv
        - Newest test_ratio%       -> test.csv
        """
        try:
            if TIMESTAMP_COLUMN not in dataframe.columns:
                raise ValueError(
                    f"Required timestamp column '{TIMESTAMP_COLUMN}' not found for OOT split."
                )

            df_sorted = dataframe.copy()
            df_sorted["_parsed_ts"] = pd.to_datetime(df_sorted[TIMESTAMP_COLUMN])
            df_sorted = df_sorted.sort_values(by="_parsed_ts", ascending=True).reset_index(
                drop=True
            )

            split_idx = int(len(df_sorted) * (1.0 - self.config.train_test_split_ratio))
            train_df = df_sorted.iloc[:split_idx].drop(columns=["_parsed_ts"])
            test_df = df_sorted.iloc[split_idx:].drop(columns=["_parsed_ts"])

            self.config.training_file_path.parent.mkdir(parents=True, exist_ok=True)
            train_df.to_csv(self.config.training_file_path, index=False)
            test_df.to_csv(self.config.testing_file_path, index=False)

            logger.info(
                f"OOT Split completed | Train: {len(train_df)} rows "
                f"({train_df[TIMESTAMP_COLUMN].iloc[0]} -> {train_df[TIMESTAMP_COLUMN].iloc[-1]}) | "
                f"Fraud Rate: {train_df[TARGET_COLUMN].mean() * 100:.2f}%"
            )
            logger.info(
                f"OOT Split completed | Test:  {len(test_df)} rows "
                f"({test_df[TIMESTAMP_COLUMN].iloc[0]} -> {test_df[TIMESTAMP_COLUMN].iloc[-1]}) | "
                f"Fraud Rate: {test_df[TARGET_COLUMN].mean() * 100:.2f}%"
            )

            return len(train_df), len(test_df)
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        """Executes end-to-end Data Ingestion and returns DataIngestionArtifact."""
        try:
            logger.info("========== Starting Data Ingestion Component ==========")
            dataframe = self.export_data_into_feature_store()
            train_rows, test_rows = self.split_data_out_of_time(dataframe)

            artifact = DataIngestionArtifact(
                trained_file_path=self.config.training_file_path,
                test_file_path=self.config.testing_file_path,
                train_rows=train_rows,
                test_rows=test_rows,
            )
            logger.info(f"Data Ingestion Artifact: {artifact}")
            logger.info("========== Completed Data Ingestion Component ==========")
            return artifact
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e
