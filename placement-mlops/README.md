# Student Placement Prediction System

Production-ready MLOps project for predicting whether a student will be placed based on academic, aptitude, communication, project, and internship signals.

## Architecture

```mermaid
flowchart LR
    A[placement.csv] --> B[Preprocess and Validate]
    B --> C[Train/Test Split]
    C --> D[RandomForestClassifier Pipeline]
    D --> E[Evaluation Metrics]
    D --> F[Joblib Model Artifact]
    E --> G[MLflow Tracking and Registry]
    F --> H[FastAPI /predict]
    H --> I[Docker Container]
    I --> J[GitHub Actions CI]
```

## Project Structure

```text
placement-mlops/
├── data/
│   └── placement.csv
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   └── evaluate.py
├── app/
│   └── main.py
├── models/
├── tests/
│   └── test_api.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .gitignore
├── README.md
└── .github/
    └── workflows/
        └── ci.yml
```

## Features

- Python 3.11 machine-learning pipeline with Pandas, NumPy, and Scikit-learn
- Dataset validation, preprocessing, stratified train/test split, and processed-data artifacts
- RandomForestClassifier training with Accuracy, Precision, Recall, F1 Score, and Confusion Matrix
- MLflow experiment tracking, artifacts, and model registration
- FastAPI prediction service with Pydantic validation and structured error handling
- Docker image and Docker Compose service definitions
- GitHub Actions workflow for tests, training, API verification, and Docker build
- Pytest coverage for health, prediction, and invalid input behavior

## Local Setup

Create and activate a Python 3.11 environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Run tests:

```bash
pytest -q
```

Train the model:

```bash
python -m src.train
```

Start the API:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open API docs:

```text
http://localhost:8000/docs
```

## API Usage

Health check:

```bash
curl http://localhost:8000/health
```

Response:

```json
{
  "status": "healthy"
}
```

Prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"cgpa":8.5,"aptitude_score":85,"communication_score":80,"projects_count":3,"internships_count":1}'
```

Response:

```json
{
  "prediction": 1,
  "result": "Placed"
}
```

## Docker

Build the image:

```bash
docker build -t placement-mlops .
```

Run the API:

```bash
docker run -p 8000:8000 placement-mlops
```

Run with Docker Compose:

```bash
docker compose up --build
```

The API will be available at `http://localhost:8000`, and the MLflow UI service will be available at `http://localhost:5000`.

## MLflow Usage

Training writes MLflow runs to `mlruns/` by default:

```bash
python -m src.train
mlflow ui --backend-store-uri ./mlruns --host 0.0.0.0 --port 5000
```

Environment variables:

```bash
export MLFLOW_TRACKING_URI=file:///absolute/path/to/placement-mlops/mlruns
export MLFLOW_EXPERIMENT_NAME=StudentPlacementPrediction
export MLFLOW_REGISTERED_MODEL_NAME=StudentPlacementRandomForest
export MODEL_PATH=models/model.joblib
```

On Windows PowerShell:

```powershell
$env:MLFLOW_TRACKING_URI=(Resolve-Path .\mlruns).Path.Replace('\', '/')
$env:MLFLOW_TRACKING_URI="file:///$($env:MLFLOW_TRACKING_URI)"
$env:MLFLOW_EXPERIMENT_NAME="StudentPlacementPrediction"
$env:MLFLOW_REGISTERED_MODEL_NAME="StudentPlacementRandomForest"
$env:MODEL_PATH="models/model.joblib"
```

## Configuration

The project supports these environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PLACEMENT_DATA_PATH` | `data/placement.csv` | Raw dataset path |
| `PROCESSED_DATA_DIR` | `data/processed` | Processed train/test output directory |
| `MODEL_DIR` | `models` | Model artifact directory |
| `MODEL_PATH` | `models/model.joblib` | Model artifact path used by training and API |
| `METRICS_PATH` | `models/metrics.json` | Evaluation metrics output path |
| `TEST_SIZE` | `0.2` | Test split size |
| `RANDOM_STATE` | `42` | Reproducibility seed |
| `RF_N_ESTIMATORS` | `250` | Random forest tree count |
| `RF_MAX_DEPTH` | unset | Random forest maximum depth |
| `LOG_LEVEL` | `INFO` | Application log level |

## Screenshots

Add project screenshots in these locations when documenting a live deployment:

- `docs/screenshots/fastapi-docs.png`
- `docs/screenshots/health-endpoint.png`
- `docs/screenshots/predict-endpoint.png`
- `docs/screenshots/mlflow-run.png`

## CI/CD

The GitHub Actions workflow in `.github/workflows/ci.yml` performs:

1. Dependency installation
2. Pytest execution
3. Model training
4. FastAPI health and prediction verification
5. Docker image build
