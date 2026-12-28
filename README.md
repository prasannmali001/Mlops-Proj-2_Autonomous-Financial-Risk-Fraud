# Autonomous Financial Risk & Fraud Detection MLOps Platform

An end-to-end, production-grade **Financial Fraud Detection MLOps System** engineered from scratch with modular OOP architecture, **Out-of-Time (OOT) validation**, **INR Business Cost-Sensitive Thresholding**, **Calibrated Gradient Boosting**, **SHAP Top-3 Reason Codes**, **Shadow Mode Deployment**, **Redis Online Velocity Cache**, **DVC + MLflow Versioning**, **Evidently AI Self-Healing Drift Monitoring**, **Prometheus/Grafana Observability**, and **GitHub Actions CI/CD**.

---

## System Architecture

```text
                        ┌──────────────────────────────────────────────────────┐
                        │            OFFLINE TRAINING & VERSIONING             │
                        │                                                      │
  MongoDB Atlas (25k) ──► OOT Split (80/20) ──► Pandera Data Contract Gate     │
                        │         │                                            │
                        │         ▼                                            │
                        │  RobustScaler + OHE ──► XGBoost / LGBM / RF Bake-Off │
                        │         │                       │                    │
                        │         │              Platt Calibration +           │
                        │         │          INR Cost Matrix (₹10k FN / ₹200 FP)│
                        │         ▼                       ▼                    │
                        │  DVC Pipeline (dvc.yaml) ◄── Champion vs Challenger  │
                        │  MLflow Registry (@champion) ──► model.joblib        │
                        └──────────────────────────┬───────────────────────────┘
                                                   │
                        ┌──────────────────────────▼───────────────────────────┐
                        │           REAL-TIME SERVING & OBSERVABILITY          │
                        │                                                      │
  Payment JSON ──► Pydantic v2 ──► Redis Online Velocity (<5ms, 600s TTL)      │
                        │                 │                                    │
                        │                 ▼                                    │
                        │   FastAPI Shadow Router (Champion Live + SHAP Top-3) │
                        │        ├──► <50ms Response to Client / Fintech UI    │
                        │        └──► BackgroundTasks:                         │
                        │               • Silent Shadow Challenger Scoring     │
                        │               • MongoDB Atlas Audit Logs             │
                        │                                                      │
  Locust Load Test ──► /metrics ──► Prometheus ──► Grafana Live Dashboard      │
  Audit Logs ──► Evidently AI + PSI Drift Monitor ──► Auto-Retrain Trigger     │
                        └──────────────────────────────────────────────────────┘
