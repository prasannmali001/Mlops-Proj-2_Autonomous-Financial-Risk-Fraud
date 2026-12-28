# ADR-001: Lean Modular MLOps Stack vs. Heavy Distributed Orchestration

- **Status:** Accepted
- **Date:** 2026-12-29
- **Context:** Autonomous Financial Risk & Fraud Detection MLOps Platform

## 1. Context & Problem Statement
Building a real-time financial fraud detection system requires:
1. Strict zero-leakage temporal training (Out-of-Time split) and reproducible data/model versioning.
2. Sub-50ms online inference with real-time velocity features (10-minute card transaction counts/spend).
3. Safe model rollouts without exposing live customers to unvalidated Challenger models.
4. Regulatory explainability (SHAP Top-3 Reason Codes) and continuous drift monitoring.

A common anti-pattern in portfolio and early-stage production systems is over-engineering with Apache Airflow, Kubernetes (EKS), KServe, and Kafka before validating throughput requirements, resulting in high cloud burn and brittle local reproducibility.

## 2. Architectural Decisions & Trade-Offs

| Layer | Chosen Stack | Rejected Alternative | Rationale |
| :--- | :--- | :--- | :--- |
| **Pipeline Orchestration** | Modular OOP Python + **DVC (`dvc.yaml`)** | Apache Airflow / Kubeflow | DVC provides MD5-hashed DAG caching, instant `git checkout + dvc checkout` time-travel, and zero daemon overhead. |
| **Dual Feature Store** | **MongoDB Atlas** (Offline/Audit) + **Redis** (Online 600s TTL) | Feast + Snowflake | Delivers `< 5ms` online velocity lookups with graceful fallback when Redis is unavailable, while keeping permanent RBI-compliant audit logs in MongoDB. |
| **Serving & Rollout** | **FastAPI** + Custom **Shadow Mode Router** (`BackgroundTasks`) | KServe / Seldon Core | Evaluates Challenger models on live production traffic with **zero added user latency** and **zero business risk**, without Kubernetes operational complexity. |
| **Experiment & Registry** | **MLflow** (SQLite Backend + `@champion` Alias) | Proprietary SaaS / Custom DB | Full Model Registry lifecycle (`@champion` rollback) with 1-line `MLFLOW_TRACKING_URI` swap to Databricks/AWS/DagsHub. |
| **Observability & Drift** | **Evidently AI + PSI** + **Prometheus + Grafana** + **Locust** | Datadog / Arize AI | Open-source, self-hosted, zero vendor lock-in, with automated self-healing retraining triggers. |

## 3. Core ML Engineering Decisions
- **Out-of-Time (OOT) 80/20 Split:** Prevents future-to-past leakage inherent in random splits on financial time-series data.
- **Platt Calibration + INR Cost Matrix (`FN = ₹10,000`, `FP = ₹200`):** Corrects probability inflation caused by `scale_pos_weight` (~38.14) and shifts the decision cutoff from `0.50` to the cost-optimal `0.26`, cutting business loss significantly.
- **Unified `FraudDetectionModel` Wrapper:** Bundles `RobustScaler + OneHotEncoder`, calibrated classifier, optimal threshold, and feature names into a single `.joblib` artifact to eliminate Training-Serving Skew.

## 4. 10x–100x Scale Migration Path
Because business logic (`src/fraud_mlops/components/`) is strictly decoupled from infrastructure (`serving/`, `dvc.yaml`, `docker-compose.yml`), scaling requires **zero ML code rewrites**:
- **Orchestration:** Trigger `dvc_stage_runner.py` stages via **Apache Airflow / Prefect** DAGs.
- **Serving:** Deploy the existing `Dockerfile` behind **Kubernetes (EKS/GKE) HPA** or **KServe** with traffic splitting.
- **Streaming Velocity:** Replace synchronous Redis increments with **Kafka + Apache Flink** writing rolling windows into Redis Cluster.
- **Artifact Remote:** Point `dvc remote` to **AWS S3 / GCS** and MLflow backend to managed **PostgreSQL + S3**.
