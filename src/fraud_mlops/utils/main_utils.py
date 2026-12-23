import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml

from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger


def read_yaml_file(file_path: str | Path) -> dict[str, Any]:
    """Reads a YAML file safely and returns its contents as a dictionary."""
    try:
        with open(file_path, "r", encoding="utf-8") as yaml_file:
            content = yaml.safe_load(yaml_file)
            return content if isinstance(content, dict) else {}
    except Exception as e:
        raise FraudMLOpsException(e, sys) from e


def write_yaml_file(file_path: str | Path, content: object, replace: bool = False) -> None:
    """Writes a Python object to a YAML file."""
    try:
        file_path = Path(file_path)
        if replace and file_path.exists():
            os.remove(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as file:
            yaml.safe_dump(content, file, sort_keys=False)
    except Exception as e:
        raise FraudMLOpsException(e, sys) from e


def save_object(file_path: str | Path, obj: object) -> None:
    """Saves a Python/ML object to disk using joblib."""
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(obj, file_path)
        logger.info(f"Saved object successfully at: {file_path}")
    except Exception as e:
        raise FraudMLOpsException(e, sys) from e


def load_object(file_path: str | Path) -> Any:
    """Loads a saved Python/ML object from disk using joblib."""
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Object file not found: {file_path}")
        obj = joblib.load(file_path)
        logger.info(f"Loaded object successfully from: {file_path}")
        return obj
    except Exception as e:
        raise FraudMLOpsException(e, sys) from e


def save_numpy_array_data(file_path: str | Path, array: np.ndarray) -> None:
    """Saves a NumPy array to disk."""
    try:
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            np.save(file_obj, array)
        logger.info(f"Saved NumPy array at: {file_path} | shape={array.shape}")
    except Exception as e:
        raise FraudMLOpsException(e, sys) from e


def load_numpy_array_data(file_path: str | Path) -> np.ndarray:
    """Loads a NumPy array from disk."""
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"NumPy file not found: {file_path}")
        with open(file_path, "rb") as file_obj:
            return np.load(file_obj)
    except Exception as e:
        raise FraudMLOpsException(e, sys) from e






#   src/fraud_mlops/utils/main_utils.py
#                                  (Common Toolbox)
#                                         │
#         ┌───────────────────────────────┼───────────────────────────────┐
#         ▼                               ▼                               ▼
# [YAML Helpers]                  [Joblib Helpers]                [NumPy Helpers]
# read_yaml / write_yaml          save_object / load_object       save_numpy / load_numpy
#         │                               │                               │
#         ├── data_validation.py          ├── data_transformation.py      ├── data_transformation.py
#         │   (reads schema.yaml,         │   (saves preprocessing.joblib)│   (saves train.npy, test.npy)
#         │    writes report.yaml)        │                               │
#         │                               ├── model_trainer.py            └── model_trainer.py
#         └── model_evaluation.py         │   (saves model.joblib)            (loads train.npy, test.npy)
#             (writes eval_report.yaml)   │
#                                         └── serving/app.py (FastAPI)
#                                             (loads Champion model.joblib)
