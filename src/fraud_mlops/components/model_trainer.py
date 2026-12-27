import sys
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from fraud_mlops.constants import (
    FALSE_NEGATIVE_COST_INR,
    FALSE_POSITIVE_COST_INR,
    PARAMS_FILE_PATH,
)
from fraud_mlops.entity.artifact_entity import (
    ClassificationMetricArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from fraud_mlops.entity.config_entity import ModelTrainerConfig
from fraud_mlops.entity.estimator import FraudDetectionModel
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger
from fraud_mlops.utils.main_utils import (
    load_numpy_array_data,
    load_object,
    read_yaml_file,
    save_object,
)


class ModelTrainer:
    """
    Component 4: Trains multiple fraud classifiers (XGBoost, LightGBM, RandomForest),
    selects winner by PR-AUC, calibrates probabilities, optimizes INR business-cost
    threshold, and saves a unified FraudDetectionModel.
    """

    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_config: ModelTrainerConfig,
    ) -> None:
        try:
            self.transformation_artifact = data_transformation_artifact
            self.config = model_trainer_config
            self.params: dict[str, Any] = read_yaml_file(PARAMS_FILE_PATH)
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def _build_candidate_models(self, scale_pos_weight: float) -> dict[str, Any]:
        """Initializes candidate classifiers using hyperparameters from params.yaml."""
        random_state = int(self.params.get("base", {}).get("random_state", 42))
        model_params = self.params.get("model_trainer", {}).get("models", {})

        xgb_cfg = model_params.get("xgboost", {})
        lgbm_cfg = model_params.get("lightgbm", {})
        rf_cfg = model_params.get("random_forest", {})

        return {
            "xgboost": XGBClassifier(
                n_estimators=int(xgb_cfg.get("n_estimators", 200)),
                max_depth=int(xgb_cfg.get("max_depth", 5)),
                learning_rate=float(xgb_cfg.get("learning_rate", 0.05)),
                subsample=float(xgb_cfg.get("subsample", 0.8)),
                colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.8)),
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                random_state=random_state,
                n_jobs=-1,
            ),
            "lightgbm": LGBMClassifier(
                n_estimators=int(lgbm_cfg.get("n_estimators", 200)),
                max_depth=int(lgbm_cfg.get("max_depth", 6)),
                learning_rate=float(lgbm_cfg.get("learning_rate", 0.05)),
                num_leaves=int(lgbm_cfg.get("num_leaves", 31)),
                scale_pos_weight=scale_pos_weight,
                random_state=random_state,
                verbose=-1,
                n_jobs=-1,
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=int(rf_cfg.get("n_estimators", 150)),
                max_depth=int(rf_cfg.get("max_depth", 10)),
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
        }

    @staticmethod
    def find_cost_optimal_threshold(
        y_true: np.ndarray,
        y_probs: np.ndarray,
        fn_cost: float = FALSE_NEGATIVE_COST_INR,
        fp_cost: float = FALSE_POSITIVE_COST_INR,
    ) -> tuple[float, float]:
        """Scans thresholds [0.05..0.95] to minimize total INR business loss."""
        best_threshold = 0.50
        min_total_cost = float("inf")

        for threshold in np.arange(0.05, 0.96, 0.01):
            y_pred = (y_probs >= threshold).astype(np.int64)
            _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            total_cost = float(fn * fn_cost + fp * fp_cost)
            if total_cost < min_total_cost:
                min_total_cost = total_cost
                best_threshold = round(float(threshold), 2)

        return best_threshold, min_total_cost

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        """Trains, benchmarks, calibrates, and saves the best FraudDetectionModel."""
        try:
            logger.info("========== Starting Model Trainer Component ==========")

            train_arr = load_numpy_array_data(
                self.transformation_artifact.transformed_train_file_path
            )
            test_arr = load_numpy_array_data(
                self.transformation_artifact.transformed_test_file_path
            )

            X_train, y_train = train_arr[:, :-1], train_arr[:, -1].astype(np.int64)
            X_test, y_test = test_arr[:, :-1], test_arr[:, -1].astype(np.int64)

            neg_count = int((y_train == 0).sum())
            pos_count = max(int((y_train == 1).sum()), 1)
            scale_pos_weight = float(neg_count / pos_count)
            logger.info(
                f"Class balance | Genuine={neg_count}, Fraud={pos_count}, "
                f"scale_pos_weight={scale_pos_weight:.2f}"
            )

            candidates = self._build_candidate_models(scale_pos_weight)
            best_model_name = ""
            best_base_model: Any = None
            best_pr_auc = -1.0

            for name, model in candidates.items():
                model.fit(X_train, y_train)
                probs = model.predict_proba(X_test)[:, 1]
                pr_auc = float(average_precision_score(y_test, probs))
                roc_auc = float(roc_auc_score(y_test, probs))
                logger.info(
                    f"Candidate [{name:13s}] | PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}"
                )
                if pr_auc > best_pr_auc:
                    best_pr_auc = pr_auc
                    best_model_name = name
                    best_base_model = model

            logger.info(
                f"Selected Winner: [{best_model_name}] (Un-calibrated PR-AUC={best_pr_auc:.4f}). "
                "Applying 3-fold Platt Probability Calibration..."
            )

            calibrated_model = CalibratedClassifierCV(
                estimator=clone(best_base_model),
                method="sigmoid",
                cv=3,
            )
            calibrated_model.fit(X_train, y_train)

            cal_probs = calibrated_model.predict_proba(X_test)[:, 1]
            eval_cfg = self.params.get("model_evaluation", {})
            fn_cost = float(eval_cfg.get("fn_cost_inr", FALSE_NEGATIVE_COST_INR))
            fp_cost = float(eval_cfg.get("fp_cost_inr", FALSE_POSITIVE_COST_INR))

            optimal_threshold, total_cost_inr = self.find_cost_optimal_threshold(
                y_test, cal_probs, fn_cost=fn_cost, fp_cost=fp_cost
            )
            y_pred_opt = (cal_probs >= optimal_threshold).astype(np.int64)

            final_pr_auc = float(average_precision_score(y_test, cal_probs))
            final_roc_auc = float(roc_auc_score(y_test, cal_probs))
            final_f1 = float(f1_score(y_test, y_pred_opt, zero_division=0))
            final_precision = float(precision_score(y_test, y_pred_opt, zero_division=0))
            final_recall = float(recall_score(y_test, y_pred_opt, zero_division=0))

            logger.info(
                f"Calibrated [{best_model_name}] | PR-AUC={final_pr_auc:.4f} | "
                f"ROC-AUC={final_roc_auc:.4f} | F1={final_f1:.4f} | "
                f"Precision={final_precision:.4f} | Recall={final_recall:.4f} | "
                f"Optimal Threshold={optimal_threshold:.2f} | Total Loss=INR {total_cost_inr:,.0f}"
            )

            if final_pr_auc < self.config.expected_pr_auc:
                raise ValueError(
                    f"Best model PR-AUC ({final_pr_auc:.4f}) is below expected gate "
                    f"({self.config.expected_pr_auc:.4f}). Rejecting model."
                )

            preprocessor = load_object(
                self.transformation_artifact.transformed_object_file_path
            )
            fraud_model = FraudDetectionModel(
                preprocessing_object=preprocessor,
                trained_model_object=calibrated_model,
                optimal_threshold=optimal_threshold,
                feature_names=self.transformation_artifact.feature_names,
                model_name=best_model_name,
            )
            save_object(self.config.trained_model_file_path, fraud_model)

            metric_artifact = ClassificationMetricArtifact(
                pr_auc=final_pr_auc,
                roc_auc=final_roc_auc,
                f1_score=final_f1,
                precision=final_precision,
                recall=final_recall,
                optimal_threshold=optimal_threshold,
                total_cost_inr=total_cost_inr,
            )

            artifact = ModelTrainerArtifact(
                trained_model_file_path=self.config.trained_model_file_path,
                best_model_name=best_model_name,
                metric_artifact=metric_artifact,
            )
            logger.info(f"Model Trainer Artifact: {artifact}")
            logger.info("========== Completed Model Trainer Component ==========")
            return artifact
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e




"""""  [INPUT 1: DataTransformationArtifact]    [INPUT 2: ModelTrainerConfig]    [INPUT 3: config/params.yaml]
   • train.npy & test.npy                   • trained_model_file_path        • xgboost/lgbm/rf settings
   • preprocessing.joblib                   • expected_pr_auc = 0.65         • fn_cost_inr, fp_cost_inr
   • feature_names (SHAP ke liye)
              │                                          │                                │
              └──────────────────────────────────────────┼────────────────────────────────┘
                                                         ▼
╔═════════════════════════════════════════════════════════════════════════════════════════════╗
║                         Component 4: ModelTrainer (model_trainer.py)                        ║
║                                                                                             ║
║  1. Load train.npy & test.npy  ──► Split X (features) & y (is_fraud)                        ║
║  2. Calculate scale_pos_weight = Genuine / Fraud  (~49.0)                                   ║
║  3. Multi-Model Bake-Off: XGBoost vs LightGBM vs RandomForest ──► Pick highest PR-AUC       ║
║  4. clone(winner) ──► 3-Fold Sigmoid Calibration (CalibratedClassifierCV)                   ║
║  5. Scan thresholds [0.05..0.95] ──► Minimize (FN × ₹10,000) + (FP × ₹200)                  ║
║  6. Quality Gate: PR-AUC < 0.65 ? ──► YES: STOP (ValueError) | NO: PASS!                    ║
║  7. Load preprocessing.joblib ──► Pack into FraudDetectionModel (estimator.py)              ║
╚══════════════════════════════════════════╤═══════════════════════════════════╤══════════════╝
                                           │                                   │
                                           ▼                                   ▼
                        [OUTPUT 1: HARD DISK]                     [OUTPUT 2: RAM RECEIPT]
                        artifacts/<ts>/model_trainer/             ModelTrainerArtifact
                        trained_model/model.joblib                 ├── trained_model_file_path
                        (FraudDetectionModel Box:                  ├── best_model_name
                         prep + calibrated model +                 └── metric_artifact
                         threshold + feature_names +                   (PR-AUC, ROC-AUC, F1,
                         model_name)                                    Precision, Recall,
                                                                        threshold, total_cost_inr)
                                                                               │
                                                                               ▼
                                                                   Component 5: ModelEvaluation
                                                                   (Challenger vs Champion test!)  """


