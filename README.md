# Mini MLOps Delivery

An end-to-end educational Machine Learning and MLOps project
for predicting delivery times based on distance and package count.

## Project Overview

This project demonstrates the machine learning lifecycle,
from data preparation and model training to API development,
containerization, CI/CD, cloud deployment, and monitoring.

## Architecture

```mermaid
flowchart TD
    A[Synthetic Dataset] --> B[Data Preparation]
    B --> C[Model Training]
    C --> D[Model Evaluation]
    D --> E[MLflow Model Registry]
    E --> F[FastAPI REST API]
    F --> G[Automated Testing]
    G --> H[Docker Image]
    H --> I[GitHub Actions CI/CD]
    I --> J[GitHub Container Registry]
    J --> K[Manual Azure Deployment]
    K --> L[SSH Tunneling]
    H --> M[Local Prometheus Monitoring]
    M --> N[Grafana Dashboard]
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | pandas, NumPy |
| Machine Learning | scikit-learn, PyTorch |
| Experiment Tracking | MLflow |
| API Development | FastAPI, REST API, Uvicorn |
| Testing | pytest |
| Integrity Verification | SHA-256 |
| Version Control | Git, GitHub |
| Containerization | Docker, Docker Compose |
| Automation | GitHub Actions, CI/CD |
| Container Registry | GHCR |
| Cloud Computing | Microsoft Azure |
| Security | SSH, SSH Tunneling, OIDC, Azure RBAC |
| Monitoring | Prometheus, Grafana, PromQL |

## Dataset and Model Performance

The project uses 200 synthetic delivery records.

- Training samples: 160
- Testing samples: 40
- Input features: Distance and package count
- Target: Delivery time in minutes
- Algorithm: Linear Regression
- PyTorch implementation for comparison

| Metric | Result |
|---|---:|
| MAE | 1.88 minutes |
| RMSE | 2.12 minutes |
| Automated Tests | 7/7 passed |

These results are based on synthetic data and do not
represent validated real-world delivery performance.

## Project Structure

```text
mini-mlops-delivery/
├── .github/
│   └── workflows/
│       ├── ci.yaml
│       └── azure-oidc.yaml
├── monitoring/
│   ├── dashboards/
│   ├── datasources/
│   ├── provisioning/
│   └── prometheus.yml
├── app.py
├── data_demo.py
├── train_model.py
├── train_torch.py
├── track_model.py
├── test_app.py
├── requirements.txt
├── Dockerfile
├── compose.yaml
├── compose.override.yaml
├── SHA256SUMS
├── .dockerignore
├── .gitignore
└── README.md
```

## Getting Started

Requirements: Git, Docker and Docker Compose.

```bash
git clone https://github.com/abdelrahmanfetih/mini-mlops-delivery.git
cd mini-mlops-delivery

docker build -t mini-mlops-delivery:1.0 .
docker compose up -d
```

Repository access is required if the repository is private.

## Application Services

| Service | URL |
|---|---|
| FastAPI Swagger UI | http://localhost:8004/docs |
| MLflow | http://localhost:5004 |
| Prometheus | http://localhost:9094 |
| Grafana | http://localhost:3004 |

All published service ports are bound to localhost.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Application health check |
| POST | /predict | Predict delivery time |
| GET | /metrics | Export Prometheus metrics |

### Prediction Example

```bash
curl -X POST http://localhost:8004/predict \
  -H "Content-Type: application/json" \
  -d '{"distance":10,"packages":5}'
```

Expected response:

```json
{
  "delivery_time": 50.24,
  "unit": "minutes",
  "model_version": 1
}
```

## Automated Testing

```bash
docker run --rm mini-mlops-delivery:1.0 python -m pytest -v
```

Tests cover application health, prediction accuracy for
a known example, and input validation.

## CI/CD Pipeline

GitHub Actions automates:

1. Source code checkout
2. Docker image building
3. SHA-256 training script integrity verification
4. Model training and registration during image building
5. Automated API testing
6. Container image publication to GHCR

Images are tagged using the main branch and Git commit SHA.
Image digests provide exact content-based image references.

## Cloud Deployment and Security

The application was manually deployed on an Azure virtual
machine using a tested container image from GHCR.

Security mechanisms include:

- SSH private-key authentication
- SSH local port forwarding
- Loopback-only application ports
- Digest-based image deployment
- Temporary registry authentication
- OIDC workload identity federation
- Azure RBAC with VM-scoped Reader permissions

A separate GitHub Actions workflow is configured to
demonstrate federated Azure authentication and read-only
resource access.

## Monitoring

Prometheus collects application metrics, while Grafana
provides a provisioned monitoring dashboard.

The dashboard includes:

- API Availability (Prometheus scrape health)
- Request Throughput
- P95 Latency (histogram-based estimate)
- HTTP 5xx Server Error Rate
- API Process Memory
- API Process CPU Usage

## Project Limitations

This is an educational project rather than a production
system.

- The dataset is synthetic.
- Azure deployment is manual.
- Monitoring is configured locally.
- MLflow and the API use separate local model stores.
- Automated retraining and model drift detection are
  outside the current project scope.

## Stop the Application

```bash
docker compose stop
```

Restart:

```bash
docker compose up -d
```

## Author

**Abdelrahman Fetih**

Computer Engineering | Software Engineering | AI & MLOps

GitHub: https://github.com/abdelrahmanfetih
