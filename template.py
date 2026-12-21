import os
from pathlib import Path

project_name = "fraud_mlops"

list_of_files = [
    # CI/CD Factory Floor
    ".github/workflows/ci.yml",
    ".github/workflows/cd.yml",

    # Central Configs
    "config/schema.yaml",
    "config/model.yaml",
    "config/monitoring.yaml",

    # DVC Data Layers
    "data/raw/.gitkeep",
    "data/interim/.gitkeep",
    "data/processed/.gitkeep",

    # Core Modular Package (Vehicle Insurance Style — Upgraded!)
    f"src/{project_name}/__init__.py",
    f"src/{project_name}/constants/__init__.py",
    f"src/{project_name}/entity/__init__.py",
    f"src/{project_name}/entity/config_entity.py",
    f"src/{project_name}/entity/artifact_entity.py",
    f"src/{project_name}/entity/estimator.py",
    f"src/{project_name}/entity/cloud_estimator.py",
    f"src/{project_name}/configuration/__init__.py",
    f"src/{project_name}/configuration/db_connection.py",
    f"src/{project_name}/configuration/mlflow_connection.py",
    f"src/{project_name}/configuration/redis_connection.py",
    f"src/{project_name}/components/__init__.py",
    f"src/{project_name}/components/data_ingestion.py",
    f"src/{project_name}/components/data_validation.py",
    f"src/{project_name}/components/data_transformation.py",
    f"src/{project_name}/components/model_trainer.py",
    f"src/{project_name}/components/model_evaluation.py",
    f"src/{project_name}/components/model_pusher.py",
    f"src/{project_name}/components/data_drift_monitor.py",
    f"src/{project_name}/pipelines/__init__.py",
    f"src/{project_name}/pipelines/training_pipeline.py",
    f"src/{project_name}/pipelines/prediction_pipeline.py",
    f"src/{project_name}/pipelines/monitoring_pipeline.py",
    f"src/{project_name}/schemas/__init__.py",
    f"src/{project_name}/schemas/prediction_schema.py",
    f"src/{project_name}/logger/__init__.py",
    f"src/{project_name}/exception/__init__.py",
    f"src/{project_name}/utils/__init__.py",
    f"src/{project_name}/utils/main_utils.py",

    # Serving + Shadow Router + Load Testing
    "serving/__init__.py",
    "serving/app.py",
    "serving/router.py",
    "serving/templates/index.html",
    "serving/static/css/style.css",
    "serving/load_testing/locustfile.py",

    # Observability (Prometheus + Grafana)
    "monitoring/prometheus/prometheus.yml",
    "monitoring/grafana/dashboards/.gitkeep",

    # Testing Pyramid
    "tests/__init__.py",
    "tests/unit/test_business_cost.py",
    "tests/unit/test_transformation.py",
    "tests/integration/test_pipeline.py",
    "tests/contract/test_api_contract.py",

    # Living Engineering Docs
    "docs/architecture/ADR-001-tech-stack.md",
    "docs/runbooks/drift-and-rollback.md",

    # Notebooks
    "notebooks/01_eda_and_experiments.ipynb",

    # Root MLOps & DevX Files
    "dvc.yaml",
    "params.yaml",
    "Dockerfile",
    "docker-compose.yml",
    "Makefile",
    ".pre-commit-config.yaml",
    "pyproject.toml",
    "requirements.txt",
    ".gitignore",
    "projectflow.txt",
    "crashcourse.txt",
    "README.md",
]

for filepath in list_of_files:
    filepath = Path(filepath)
    filedir, filename = os.path.split(filepath)
    if filedir != "":
        os.makedirs(filedir, exist_ok=True)
    if (not os.path.exists(filepath)) or (os.path.getsize(filepath) == 0):
        with open(filepath, "w", encoding="utf-8") as f:
            pass
        print(f"Created: {filepath}")
    else:
        print(f"Already exists: {filepath}")