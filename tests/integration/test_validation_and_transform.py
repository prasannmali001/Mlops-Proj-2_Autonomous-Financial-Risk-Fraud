from pathlib import Path

import numpy as np
import pandas as pd

from fraud_mlops.components.data_transformation import DataTransformation
from fraud_mlops.components.data_validation import DataValidation
from fraud_mlops.entity.artifact_entity import DataIngestionArtifact
from fraud_mlops.entity.config_entity import (
    DataTransformationConfig,
    DataValidationConfig,
    TrainingPipelineConfig,
)


def _make_sample_df(n_rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "timestamp": [f"2026-01-01T00:{i:02d}:00" for i in range(n_rows)],
            "card_id": [f"CARD_{1000 + i}" for i in range(n_rows)],
            "amount": np.round(rng.uniform(100.0, 5000.0, size=n_rows), 2),
            "user_avg_amount": np.round(rng.uniform(500.0, 3000.0, size=n_rows), 2),
            "amount_to_avg_ratio": np.round(rng.uniform(0.2, 4.0, size=n_rows), 4),
            "txn_hour": rng.integers(0, 24, size=n_rows),
            "is_international": rng.integers(0, 2, size=n_rows),
            "is_new_device": rng.integers(0, 2, size=n_rows),
            "merchant_risk_score": np.round(rng.uniform(0.05, 0.95, size=n_rows), 4),
            "txn_count_10m": rng.integers(1, 8, size=n_rows),
            "spend_10m": np.round(rng.uniform(200.0, 15000.0, size=n_rows), 2),
            "distance_from_home_km": np.round(rng.uniform(0.5, 100.0, size=n_rows), 2),
            "merchant_category": rng.choice(
                ["grocery", "electronics", "crypto"], size=n_rows
            ),
            "device_type": rng.choice(["mobile_app", "web", "pos_terminal"], size=n_rows),
            "is_fraud": rng.integers(0, 2, size=n_rows),
        }
    )


def test_validation_and_transformation_integration(tmp_path: Path) -> None:
    """Runs Pandera DataValidation -> DataTransformation inside an isolated tmp_path."""
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    _make_sample_df(40).to_csv(train_csv, index=False)
    _make_sample_df(15).to_csv(test_csv, index=False)

    pipe_cfg = TrainingPipelineConfig(artifact_dir=tmp_path / "artifacts", timestamp="test")
    ing_art = DataIngestionArtifact(
        trained_file_path=train_csv,
        test_file_path=test_csv,
        train_rows=40,
        test_rows=15,
    )

    val_art = DataValidation(ing_art, DataValidationConfig(pipe_cfg)).initiate_data_validation()
    assert val_art.validation_status is True
    assert val_art.validation_report_file_path.exists()

    trf_art = DataTransformation(
        ing_art, val_art, DataTransformationConfig(pipe_cfg)
    ).initiate_data_transformation()
    assert trf_art.transformed_object_file_path.exists()
    assert trf_art.transformed_train_file_path.exists()
    assert len(trf_art.feature_names) > 10
