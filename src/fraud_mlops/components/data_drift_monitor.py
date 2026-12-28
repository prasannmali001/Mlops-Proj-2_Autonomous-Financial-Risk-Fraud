import json
import sys
from typing import Any

import numpy as np
import pandas as pd

from fraud_mlops.constants import MONITORING_CONFIG_PATH
from fraud_mlops.entity.artifact_entity import DriftMonitorArtifact
from fraud_mlops.entity.config_entity import DriftMonitorConfig
from fraud_mlops.exception import FraudMLOpsException
from fraud_mlops.logger import logger
from fraud_mlops.utils.main_utils import read_yaml_file


def calculate_psi(
    reference: pd.Series,
    current: pd.Series,
    buckets: int = 10,
) -> float:
    """Computes Population Stability Index (PSI) for a numerical feature."""
    ref_vals = reference.dropna().to_numpy(dtype=np.float64)
    cur_vals = current.dropna().to_numpy(dtype=np.float64)
    if len(ref_vals) == 0 or len(cur_vals) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, buckets + 1)
    bin_edges = np.unique(np.quantile(ref_vals, quantiles))
    if len(bin_edges) < 3:
        return 0.0

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_vals, bins=bin_edges)
    cur_counts, _ = np.histogram(cur_vals, bins=bin_edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref_vals), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur_vals), 1), eps, 1.0)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(psi, 4)


class DataDriftMonitor:
    """
    Component 7: Compares Reference training data vs Current production data
    using Evidently AI + PSI to generate HTML/JSON drift reports and decide
    whether autonomous retraining should trigger.
    """

    def __init__(self, drift_monitor_config: DriftMonitorConfig) -> None:
        try:
            self.config = drift_monitor_config
            self.monitoring_cfg: dict[str, Any] = read_yaml_file(MONITORING_CONFIG_PATH)
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e

    def _run_evidently_report(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
    ) -> bool:
        """Generates interactive Evidently HTML drift report (compatible with v0.4–v0.7+)."""
        try:
            self.config.drift_report_html_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                # Evidently <= 0.6.x API
                from evidently.metric_preset import DataDriftPreset
                from evidently.report import Report

                report = Report(metrics=[DataDriftPreset()])
                report.run(reference_data=reference_df, current_data=current_df)
                report.save_html(str(self.config.drift_report_html_path))
                return True
            except ImportError:
                # Evidently >= 0.7.x API
                from evidently import Report as NewReport
                from evidently.presets import DataDriftPreset as NewDataDriftPreset

                snapshot = NewReport([NewDataDriftPreset()]).run(
                    current_data=current_df,
                    reference_data=reference_df,
                )
                snapshot.save_html(str(self.config.drift_report_html_path))
                return True
        except Exception as err:
            logger.warning(f"Evidently HTML generation fell back to lightweight HTML ({err})")
            return False

    def _write_fallback_html(self, summary: dict[str, Any]) -> None:
        """Writes a clean standalone HTML summary if Evidently rendering fails."""
        rows_html = "".join(
            f"<tr><td>{feat}</td><td>{score}</td><td>{'DRIFT' if score > self.config.psi_threshold else 'OK'}</td></tr>"
            for feat, score in summary["feature_psi_scores"].items()
        )
        html = (
            "<html><head><title>Fraud Drift Report</title></head>"
            "<body style='font-family:sans-serif;padding:24px;'>"
            f"<h1>Data Drift Report — Drift Detected: {summary['drift_detected']}</h1>"
            f"<p>Drifted Feature Share: {summary['drifted_feature_share']:.2%}</p>"
            "<table border='1' cellpadding='8' cellspacing='0'>"
            "<tr><th>Feature</th><th>PSI</th><th>Status</th></tr>"
            f"{rows_html}</table></body></html>"
        )
        self.config.drift_report_html_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.drift_report_html_path.write_text(html, encoding="utf-8")

    def initiate_drift_monitoring(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
    ) -> DriftMonitorArtifact:
        """Runs PSI + Evidently drift analysis and saves HTML & JSON reports."""
        try:
            logger.info("========== Starting Data Drift Monitor Component ==========")

            monitored_features: list[str] = self.monitoring_cfg.get(
                "monitored_features", []
            )
            common_cols = [
                c
                for c in monitored_features
                if c in reference_df.columns and c in current_df.columns
            ]
            if not common_cols:
                raise ValueError(
                    "No common monitored features found between reference and current data."
                )

            ref_sub = reference_df[common_cols].copy()
            cur_sub = current_df[common_cols].copy()

            # Compute per-feature PSI for all numerical columns
            psi_threshold = float(
                self.monitoring_cfg.get("drift_monitoring", {}).get(
                    "psi_threshold", self.config.psi_threshold
                )
            )
            share_threshold = float(
                self.monitoring_cfg.get("drift_monitoring", {}).get(
                    "drifted_feature_share_threshold", 0.30
                )
            )

            feature_psi_scores: dict[str, float] = {}
            drifted_features: list[str] = []

            for col in common_cols:
                if pd.api.types.is_numeric_dtype(ref_sub[col]):
                    psi_val = calculate_psi(ref_sub[col], cur_sub[col])
                    feature_psi_scores[col] = psi_val
                    if psi_val > psi_threshold:
                        drifted_features.append(col)

            num_checked = max(len(feature_psi_scores), 1)
            drifted_share = round(len(drifted_features) / num_checked, 4)
            drift_detected = bool(drifted_share >= share_threshold)

            summary = {
                "drift_detected": drift_detected,
                "drifted_feature_share": drifted_share,
                "psi_threshold": psi_threshold,
                "drifted_feature_share_threshold": share_threshold,
                "reference_rows": int(len(ref_sub)),
                "current_rows": int(len(cur_sub)),
                "drifted_features": drifted_features,
                "feature_psi_scores": feature_psi_scores,
            }

            evidently_ok = self._run_evidently_report(ref_sub, cur_sub)
            if not evidently_ok:
                self._write_fallback_html(summary)

            self.config.drift_report_json_path.parent.mkdir(parents=True, exist_ok=True)
            self.config.drift_report_json_path.write_text(
                json.dumps(summary, indent=2),
                encoding="utf-8",
            )

            logger.info(
                f"Drift Check Complete | Drift Detected={drift_detected} | "
                f"Drifted Share={drifted_share:.2%} | Drifted Features={drifted_features}"
            )
            logger.info(f"Saved HTML Report: {self.config.drift_report_html_path}")
            logger.info(f"Saved JSON Report: {self.config.drift_report_json_path}")

            artifact = DriftMonitorArtifact(
                drift_detected=drift_detected,
                drifted_feature_share=drifted_share,
                drift_report_html_path=self.config.drift_report_html_path,
                drift_report_json_path=self.config.drift_report_json_path,
            )
            logger.info("========== Completed Data Drift Monitor Component ==========")
            return artifact
        except Exception as e:
            raise FraudMLOpsException(e, sys) from e
