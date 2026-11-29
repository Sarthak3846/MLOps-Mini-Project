# MLOps Mini Project

## Project Details

- **Course:** SCSE3040 MLOps
- **Group:** G208
- **Problem ID:** MP046
- **Problem:** Pharmacy Daily Sales (Indore)
- **Batch:** 53
- **Faculty:** Dr. Saurabh Shrivastava

## Group Members

| Enrolment Number | Name |
|---|---|
| S24CSEU1160 | UMAIRAALVI |
| S24CSEU0608 | NakulLuthra |
| S24CSEU1042 | BHAWAANSHANAND |
| S24CSEU1077 | SarthakTyagi |
| S24CSEU1097 | TanishqSirohi |

## Project Overview

An end-to-end MLOps pipeline for predicting daily pharmacy sales using machine learning.

The project includes data validation and cleaning, DVC data versioning, MLflow experiment tracking and model registry, model evaluation, FastAPI deployment, Docker, GitHub Actions CI, Kubernetes configuration, drift monitoring and model retraining.

## Model Monitoring

- Most drifted feature: `stock_lines`
- Worst-served locality: Old Town
- Retraining decision: Promote v2
- v2 improvement over v1: 31.90%

## Repository Structure

- `src/`: Data processing, model training, monitoring and retraining
- `app/`: FastAPI service and logging
- `models/`: Champion model
- `tests/`: Automated tests
- `reports/`: Project findings
- `predictions/`: Holdout predictions
- `k8s/`: Kubernetes manifests
- `.github/workflows/`: CI workflow