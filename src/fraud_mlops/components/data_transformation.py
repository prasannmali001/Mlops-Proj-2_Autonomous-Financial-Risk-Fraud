import sys
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from fraud_mlops.constants import PARAMS_FILE_PATH, SCHEMA_FILE_PATH, TARGET_COLUMN
from fraud_mlops.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
)
from fraud_mlops.entity.config_entity import DataTransformationConfig
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger
from fraud_mlops.utils.main_utils import (
    read_yaml_file,
    save_numpy_array_data,
    save_object,
)


class DataTransformation:
    """
    Component 3: Builds a zero-leakage preprocessing pipeline (RobustScaler + OneHotEncoder),
    transforms OOT train/test splits into NumPy arrays, and saves preprocessing.joblib.
    """

    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_artifact: DataValidationArtifact,
        data_transformation_config: DataTransformationConfig,
    ) -> None:
        try:
            self.ingestion_artifact = data_ingestion_artifact
            self.validation_artifact = data_validation_artifact
            self.config = data_transformation_config
            self.schema_config: dict[str, Any] = read_yaml_file(SCHEMA_FILE_PATH)
            self.params: dict[str, Any] = read_yaml_file(PARAMS_FILE_PATH)
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def get_data_transformer_object(self) -> ColumnTransformer:
        """Creates a ColumnTransformer for numerical and categorical features."""
        try:
            num_columns: list[str] = self.schema_config["numerical_columns"]
            cat_columns: list[str] = self.schema_config["categorical_columns"]

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler()),
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "onehot",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, num_columns),
                    ("cat_pipeline", cat_pipeline, cat_columns),
                ],
                remainder="drop",
            )
            logger.info(
                f"Built ColumnTransformer | num_cols={len(num_columns)}, cat_cols={len(cat_columns)}"
            )
            return preprocessor
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        """Executes feature transformation and saves .npy arrays + preprocessing.joblib."""
        try:
            logger.info("========== Starting Data Transformation Component ==========")

            if not self.validation_artifact.validation_status:
                raise ValueError(
                    f"Data Validation failed. Cannot proceed to transformation: "
                    f"{self.validation_artifact.message}"
                )

            train_df = pd.read_csv(self.ingestion_artifact.trained_file_path)
            test_df = pd.read_csv(self.ingestion_artifact.test_file_path)

            drop_cols: list[str] = self.schema_config.get("drop_columns", [])
            cols_to_drop_train = [c for c in drop_cols if c in train_df.columns]
            cols_to_drop_test = [c for c in drop_cols if c in test_df.columns]

            X_train = train_df.drop(columns=cols_to_drop_train + [TARGET_COLUMN])
            y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

            X_test = test_df.drop(columns=cols_to_drop_test + [TARGET_COLUMN])
            y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

            preprocessor = self.get_data_transformer_object()

            # Fit ONLY on training data to prevent data leakage
            X_train_transformed = preprocessor.fit_transform(X_train)
            X_test_transformed = preprocessor.transform(X_test)

            feature_names: list[str] = [
                str(name) for name in preprocessor.get_feature_names_out()
            ]

            use_smote = bool(
                self.params.get("data_transformation", {}).get("use_smote", False)
            )
            if use_smote:
                random_state = int(self.params.get("base", {}).get("random_state", 42))
                logger.info("Applying SMOTE oversampling on training split only...")
                smote = SMOTE(random_state=random_state)
                X_train_transformed, y_train = smote.fit_resample(
                    X_train_transformed, y_train
                )

            train_arr = np.c_[X_train_transformed, y_train]
            test_arr = np.c_[X_test_transformed, y_test]

            save_object(self.config.transformed_object_file_path, preprocessor)
            save_numpy_array_data(self.config.transformed_train_file_path, train_arr)
            save_numpy_array_data(self.config.transformed_test_file_path, test_arr)

            artifact = DataTransformationArtifact(
                transformed_object_file_path=self.config.transformed_object_file_path,
                transformed_train_file_path=self.config.transformed_train_file_path,
                transformed_test_file_path=self.config.transformed_test_file_path,
                feature_names=feature_names,
            )
            logger.info(
                f"Data Transformation completed | train_arr={train_arr.shape}, "
                f"test_arr={test_arr.shape}, features={len(feature_names)}"
            )
            logger.info("========== Completed Data Transformation Component ==========")
            return artifact
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e
