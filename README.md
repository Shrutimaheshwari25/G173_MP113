# SCSE3040 MLOps Mini Project

# Fuel Station Daily Sales Prediction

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

## 7. Project Workflow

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

## 8. Evaluation Metric

The project uses Mean Absolute Error (MAE) to evaluate model performance.

MAE measures the average difference between actual fuel sales and predicted fuel sales.

A lower MAE indicates better prediction performance.

## 9. Repository Structure

The project is organized into different folders for data, source code, reports, testing and deployment files.

```text
G173_MP113/
│
├── .dvc/
├── .github/workflows/
│   └── ci.yml
├── app/
│   └── main.py
├── data/
│   └── raw/
│       ├── holdout_features.csv
│       ├── later.csv.dvc
│       └── train.csv.dvc
├── models/
│   └── model.joblib
├── reports/
│   ├── findings.yaml
│   └── analysis_output.txt
├── src/
│   ├── check_data.py
│   └── fuel_sales/
│       ├── __init__.py
│       ├── data.py
│       └── train.py
├── tests/
│   ├── __init__.py
│   ├── test_api.py
│   ├── test_data.py
│   └── test_model.py
├── .dvcignore
├── .gitignore
├── GROUP.md
├── PROBLEM.md
├── README.md
├── STUDENT_HANDBOOK.md
├── mlflow.db
├── params.yaml
└── requirements.txt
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
