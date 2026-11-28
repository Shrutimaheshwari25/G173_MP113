# SCSE3040 MLOps Mini Project: Fuel Station Daily Sales Prediction (Bhopal)

[![CI Pipeline](https://github.com/Shrutimaheshwari25/G173_MP113/actions/workflows/ci.yml/badge.svg)](https://github.com/Shrutimaheshwari25/G173_MP113/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-4_Replicas-326CE5?logo=kubernetes&logoColor=white)](https://kubernetes.io/)
[![MLflow Tracking](https://img.shields.io/badge/MLflow-Tracking_%26_Registry-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)

## 1. Project Details

- **Group ID:** G173
- **Problem ID:** MP113
- **Project Title:** Fuel Station Daily Sales (Bhopal)
- **Course:** SCSE3040 - MLOps
- **Faculty:** Richa Sharma
- **Batch:** 29

## 2. Group Members

| Enrollment No. | Name |
|---|---|
| S24CSEU0522 | Shreyas |
| S24CSEU0528 | Shruti Maheshwari |
| S24CSEU0556 | Souradeep Chakraborty |
| S24CSEU0521 | Shreyas Singh |

## 3. Project Objective

The main objective of this project is to develop a machine learning system that predicts the daily fuel sales of fuel stations in Bhopal.

The system predicts the expected quantity of fuel sold per day, measured in litres (`litres_per_day`).

This helps fuel station operators plan their fuel orders, avoid fuel shortages, reduce emergency tanker costs and improve inventory management.

## 4. Problem Statement

Fuel stations need to estimate their daily fuel demand accurately. Incorrect predictions can lead to fuel shortages or unnecessary fuel storage.

This project uses historical fuel station data to build a regression-based machine learning solution that predicts daily fuel sales.

## 5. Dataset Description

This project uses the provided MP113 Fuel Station Daily Sales dataset.

The dataset contains the following files:

| File | Description |
|---|---|
| `train.csv` | Historical data used for model training |
| `later.csv` | Newer data used for monitoring and retraining |
| `holdout_features.csv` | Unseen data used for final predictions |

### Important Features

- `highway_distance_km`
- `nearby_pumps`
- `price_rs`
- `trucks_passing`
- `temp_c`
- `staff`
- `ownership`
- `zone`

**Target Variable:** `litres_per_day`

## 6. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Git and GitHub
- DVC
- MLflow

### Planned MLOps Components

- FastAPI for model serving
- Docker for containerization
- GitHub Actions for CI
- Kubernetes for deployment configuration
- Pytest for testing

## 7. Project Workflow & Architecture

The project follows an end-to-end MLOps workflow:

1. Data collection and exploration.
2. Data quality analysis and identification of data issues.
3. Data cleaning and preprocessing.
4. Dataset versioning using DVC.
5. Model training and evaluation.
6. Experiment tracking using MLflow.
7. Model registration and version management.
8. Model serving through FastAPI.
9. Containerization using Docker.
10. Automated testing using GitHub Actions.
11. Monitoring, drift detection and model retraining.

### 7.1 Architecture Pipeline Diagram

```mermaid
flowchart TD
    subgraph S1["Stage 1 & 2: Data Pipeline & Training"]
        Raw["Raw Data (train.csv, later.csv)"] --> DVC["DVC Data Versioning"]
        Raw --> Clean["Data Cleaning & Preprocessing<br/>(src/fuel_sales/data.py)"]
        Clean --> Train["Model Training (Ridge / RF / GBR)<br/>(src/fuel_sales/train.py)"]
        Train --> Track["MLflow Experiment Tracking<br/>(mlflow.db)"]
        Track --> Reg["MLflow Model Registry<br/>(mp113_fuel_sales_model)"]
    end

    subgraph S3["Stage 3: Serving & Infrastructure"]
        Reg --> Serve["FastAPI Prediction Service<br/>(app/main.py)"]
        Serve --> Docker["Docker Image (python:3.12-slim)"]
        Docker --> K8sDep["Kubernetes Deployment<br/>(4 Replicas)"]
        K8sDep --> K8sSvc["Kubernetes Service<br/>(Port 80 -> 8000)"]
        CI["GitHub Actions CI Workflow"] --> Test["Automated Pytest Suite (25 Tests)"]
    end

    subgraph S4["Stage 4: Monitoring & Retraining"]
        Later["Monitoring Data (later.csv)"] --> Drift["10-bin PSI Drift Analysis<br/>(src/fuel_sales/drift.py)"]
        Later --> Eval["Subgroup Zone Error Evaluation<br/>(src/fuel_sales/evaluate.py)"]
        Later --> Retrain["Retraining Pipeline (70/30 Split)<br/>(src/fuel_sales/retrain.py)"]
        Retrain --> Promo{"Improvement >= 8.00%?<br/>(Client Rule)"}
        Promo -->|Promoted: 15.90%| Champion["Assign @champion Alias<br/>(Version 3 in MLflow)"]
        Champion --> Predict["Batch Inference on Holdout<br/>(src/fuel_sales/predict.py)"]
        Predict --> Out["predictions/holdout_predictions.csv<br/>(250 Rows)"]
    end
```

## 8. Evaluation Metric

The project uses Mean Absolute Error (MAE) to evaluate model performance.

MAE measures the average difference between actual fuel sales and predicted fuel sales.

A lower MAE indicates better prediction performance.

## 9. Repository Structure

The project is organized into structured modules for data, source code, reports, tests, configuration, and deployment manifests:

```text
G173_MP113/
│
├── .dvc/                           # DVC configuration and cache tracking
├── .github/workflows/
│   └── ci.yml                      # GitHub Actions CI automated testing pipeline
├── app/
│   └── main.py                     # FastAPI REST API with validation & JSON logging
├── data/
│   └── raw/
│       ├── holdout_features.csv    # Final holdout test features (250 rows)
│       ├── later.csv.dvc           # DVC pointer for monitoring/retraining data
│       └── train.csv.dvc           # DVC pointer for training dataset
├── k8s/
│   ├── deployment.yaml             # Kubernetes deployment (4 replicas with probes)
│   └── service.yaml                # Kubernetes ClusterIP service (port 80->8000)
├── models/
│   └── model.joblib                # Serialized champion model artifact
├── predictions/
│   └── holdout_predictions.csv     # Final generated holdout predictions
├── reports/
│   ├── findings.yaml               # Structured report of data issues, tracking & monitoring
│   └── analysis_output.txt         # Data audit analysis log
├── src/
│   ├── check_data.py               # Data audit and quality checks
│   └── fuel_sales/
│       ├── __init__.py
│       ├── data.py                 # Data cleaning and scikit-learn preprocessing
│       ├── drift.py                # 10-bin Population Stability Index (PSI) engine
│       ├── evaluate.py             # Subgroup error breakdown by zone
│       ├── predict.py              # Batch inference pipeline
│       ├── retrain.py              # Chronological retraining and promotion rule
│       └── train.py                # MLflow model training and experiment tracking
├── tests/
│   ├── __init__.py
│   ├── test_api.py                 # FastAPI integration and validation tests
│   ├── test_data.py                # Data cleaning unit tests
│   ├── test_drift.py               # Population Stability Index (PSI) tests
│   ├── test_eval.py                # Zone subgroup evaluation tests
│   ├── test_model.py               # ML model pipeline unit tests
│   └── test_retrain.py             # Retraining pipeline and promotion rule tests
├── .dockerignore                   # Docker build ignore rules
├── .dvcignore                      # DVC ignore rules
├── .gitignore                      # Git ignore rules
├── Dockerfile                      # Production Docker container definition
├── GROUP.md                        # Team members and roles
├── PROBLEM.md                      # Problem definition and client requirements
├── README.md                       # Comprehensive project documentation
├── STUDENT_HANDBOOK.md             # Course guidelines and submission checklist
├── mlflow.db                       # MLflow tracking SQLite database
├── params.yaml                     # Pipeline parameters configuration
└── requirements.txt                # Python package dependencies
```

Additional files and folders will be added as the MLOps pipeline is developed.

## 10. Stage 4: Monitoring, Retraining & Final Submission

In Stage 4, post-deployment monitoring is performed on `later.csv` (July - August 2026), model retraining is conducted on augmented data, and final predictions are generated for unseen holdout features (September 2026).

### 10.1 Population Stability Index (PSI) Drift Analysis
10-bin PSI was calculated between cleaned `train.csv` and `later.csv` across all numeric features:

| Feature | PSI Score | Status |
|---|---|---|
| `highway_distance_km` | 0.0115 | Stable (< 0.1) |
| **`nearby_pumps`** | **3.9631** | **Critical Drift (>= 0.25)** |
| `price_rs` | 0.0407 | Stable (< 0.1) |
| `trucks_passing` | 0.0397 | Stable (< 0.1) |
| `temp_c` | 0.0271 | Stable (< 0.1) |
| `staff` | 0.0370 | Stable (< 0.1) |

- **Most Drifted Feature:** `nearby_pumps` (PSI = 3.9631) due to new fuel stations opening in the surrounding area.

### 10.2 Subgroup Performance by Zone
Model v1 was evaluated on `later.csv` separately across location zones:

| Zone | Sample Count | MAE (Litres) | Segment Health |
|---|---|---|---|
| City | 135 | 1670.00 | Normal |
| Highway | 92 | 1704.83 | Normal |
| **Industrial** | 73 | **3796.34** | **Worst Served Group** |

### 10.3 Model Retraining (v2) & Client Promotion Decision
`later.csv` was sorted by date and split into:
- **First 70% (210 rows):** Combined with cleaned `train.csv` (1000 rows) to form a 1210-record augmented dataset for Model v2.
- **Last 30% (90 rows):** Unseen check partition used to compare Model v1 and Model v2.

| Model Version | Architecture | MAE on Last 30% Check | Improvement | Status |
|---|---|---|---|---|
| **Model v1** | Ridge (`alpha=1.0`) on Train only | 1924.56 litres | Baseline | Retired |
| **Model v2** | Ridge (`alpha=1.0`) on Train + 70% Later | **1618.63 litres** | **+15.90%** | **Promoted to @champion** |

- **Promotion Rule:** Client mandated promotion only if improvement is >= 8.00%.
- **Outcome:** **15.90% >= 8.00%** -> Decision: **`promoted`**.
- Model v2 was registered in MLflow registry as `mp113_fuel_sales_model` Version 3 and assigned the `@champion` alias.

### 10.4 Final Holdout Predictions
Using the promoted `@champion` model, batch predictions were generated for all 250 rows in `data/raw/holdout_features.csv` and saved to `predictions/holdout_predictions.csv` with exactly `record_id,prediction`.

---

## 11. Final Submission Self-Check (Student Handbook Section 13)

- [x] Repository is public.
- [x] `README.md` contains Group ID (`G173`), Problem ID (`MP113`), and all enrolment numbers.
- [x] `findings.yaml` has no `null` left in data_issues, tracking, and monitoring.
- [x] `mlflow.db` is committed and alias `@champion` is set to the promoted model.
- [x] GitHub Actions tab displays a Green Tick (`✔️ 1 / 1`).
- [x] `predictions/holdout_predictions.csv` contains all 250 `record_id`s.
- [x] Dockerfile, `.dockerignore`, `k8s/deployment.yaml` (4 replicas), and `k8s/service.yaml` (port 80->8000) are configured.
- [x] Every member has genuine commits under their own name.

---

## 12. Quick Start & Execution Guide

### 12.1 Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 12.2 Running Automated Test Suite
Run all 25 automated tests across API, data cleaning, model training, drift detection, and retraining:
```bash
python -m pytest -v
```

### 12.3 Running the FastAPI Service Locally
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
- Interactive Swagger API Documentation: `http://localhost:8000/docs`
- Health Probe: `http://localhost:8000/health`
- Prediction Endpoint: `POST http://localhost:8000/predict`

### 12.4 Running with Docker
```bash
# Build Docker image
docker build -t mp113-fuel-api:latest .

# Run container
docker run -p 8000:8000 mp113-fuel-api:latest
```

### 12.5 Executing Stage 4 Pipelines
- **Run Drift Detection:**
  ```bash
  python src/fuel_sales/drift.py
  ```
- **Run Subgroup Zone Evaluation:**
  ```bash
  python src/fuel_sales/evaluate.py
  ```
- **Run Retraining & Promotion Evaluation:**
  ```bash
  python src/fuel_sales/retrain.py
  ```
- **Generate Final Holdout Predictions:**
  ```bash
  python src/fuel_sales/predict.py
  ```

