import sys
from typing import Any

import pandas as pd
import pandera.pandas as pa

from fraud_mlops.constants import SCHEMA_FILE_PATH
from fraud_mlops.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
)
from fraud_mlops.entity.config_entity import DataValidationConfig
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger
from fraud_mlops.utils.main_utils import read_yaml_file, write_yaml_file


class DataValidation:
    """
    Component 2: Enforces strict Data Contracts defined in config/schema.yaml
    using Pandera range checks, column checks, and null checks.
    """

    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig,
    ) -> None:
        try:
            self.ingestion_artifact = data_ingestion_artifact
            self.config = data_validation_config
            self.schema_config: dict[str, Any] = read_yaml_file(SCHEMA_FILE_PATH)
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def _build_pandera_schema(self) -> pa.DataFrameSchema:
        """Dynamically builds a Pandera DataFrameSchema from config/schema.yaml."""
        expected_columns: dict[str, str] = self.schema_config.get("columns", {})
        constraints: dict[str, dict[str, float]] = self.schema_config.get(
            "value_constraints", {}
        )

        pandera_cols: dict[str, pa.Column] = {}
        for col_name, col_dtype in expected_columns.items():
            checks = []
            if col_name in constraints:
                min_val = constraints[col_name].get("min")
                max_val = constraints[col_name].get("max")
                checks.append(pa.Check.in_range(min_value=min_val, max_value=max_val))

            # Allow string/object compatibility across pandas versions
            pa_dtype: Any = str if col_dtype == "object" else col_dtype
            pandera_cols[col_name] = pa.Column(
                dtype=pa_dtype,
                checks=checks,
                nullable=False,
                coerce=True,
            )

        return pa.DataFrameSchema(columns=pandera_cols, strict=True)

    def _validate_dataframe(self, df: pd.DataFrame, split_name: str) -> tuple[bool, list[str]]:
        """Runs column count + Pandera contract validation on a dataframe."""
        errors: list[str] = []
        expected_cols = set(self.schema_config.get("columns", {}).keys())
        actual_cols = set(df.columns)

        missing_cols = expected_cols - actual_cols
        extra_cols = actual_cols - expected_cols

        if missing_cols:
            errors.append(f"[{split_name}] Missing columns: {sorted(missing_cols)}")
        if extra_cols:
            errors.append(f"[{split_name}] Unexpected extra columns: {sorted(extra_cols)}")

        if errors:
            return False, errors

        try:
            schema = self._build_pandera_schema()
            schema.validate(df, lazy=True)
            logger.info(f"Pandera Data Contract PASSED for [{split_name}] ({len(df)} rows).")
            return True, []
        except pa.errors.SchemaErrors as err:
            failure_summary = str(err.failure_cases.head(5).to_dict(orient="records"))
            errors.append(f"[{split_name}] Pandera contract failed: {failure_summary}")
            return False, errors

    def initiate_data_validation(self) -> DataValidationArtifact:
        """Validates train.csv and test.csv and writes validation_report.yaml."""
        try:
            logger.info("========== Starting Data Validation Component ==========")
            train_df = pd.read_csv(self.ingestion_artifact.trained_file_path)
            test_df = pd.read_csv(self.ingestion_artifact.test_file_path)

            train_ok, train_errors = self._validate_dataframe(train_df, "train")
            test_ok, test_errors = self._validate_dataframe(test_df, "test")

            all_errors = train_errors + test_errors
            validation_status = train_ok and test_ok
            message = (
                "All Data Contracts passed cleanly for train and test splits."
                if validation_status
                else " | ".join(all_errors)
            )

            report = {
                "validation_status": validation_status,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "expected_column_count": len(self.schema_config.get("columns", {})),
                "errors": all_errors,
                "message": message,
            }
            write_yaml_file(
                file_path=self.config.validation_report_file_path,
                content=report,
                replace=True,
            )

            artifact = DataValidationArtifact(
                validation_status=validation_status,
                message=message,
                validation_report_file_path=self.config.validation_report_file_path,
            )
            logger.info(f"Data Validation Artifact: {artifact}")
            logger.info("========== Completed Data Validation Component ==========")
            return artifact
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e
