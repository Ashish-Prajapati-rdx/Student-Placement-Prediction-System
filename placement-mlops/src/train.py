"""Model training pipeline with MLflow tracking."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.evaluate import evaluate_model
from src.preprocess import PROJECT_ROOT, run_preprocessing

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "model.joblib"
DEFAULT_METRICS_PATH = DEFAULT_MODEL_DIR / "metrics.json"


def get_model_dir() -> Path:
    """Return model directory from environment variables or defaults."""

    return Path(os.getenv("MODEL_DIR", DEFAULT_MODEL_DIR)).resolve()


def get_model_path() -> Path:
    """Return model path from environment variables or defaults."""

    return Path(os.getenv("MODEL_PATH", get_model_dir() / "model.joblib")).resolve()


def build_model() -> Pipeline:
    """Create the model pipeline."""

    n_estimators = int(os.getenv("RF_N_ESTIMATORS", "250"))
    max_depth_env = os.getenv("RF_MAX_DEPTH")
    max_depth = int(max_depth_env) if max_depth_env else None
    random_state = int(os.getenv("RANDOM_STATE", "42"))

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=random_state,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def configure_mlflow() -> None:
    """Configure MLflow tracking from environment variables."""

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        (PROJECT_ROOT / "mlruns").resolve().as_uri(),
    )
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "StudentPlacementPrediction")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    LOGGER.info("Using MLflow tracking URI: %s", tracking_uri)
    LOGGER.info("Using MLflow experiment: %s", experiment_name)


def save_metrics(metrics: dict[str, Any], metrics_path: Path) -> None:
    """Save evaluation metrics as JSON."""

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    LOGGER.info("Saved metrics to %s", metrics_path)


def train_model(data_path: Path | None = None) -> dict[str, Any]:
    """Train, evaluate, persist, and track the RandomForest model."""

    configure_mlflow()
    processed = run_preprocessing(data_path)
    model = build_model()

    classifier = model.named_steps["classifier"]
    params = {
        "model_type": "RandomForestClassifier",
        "n_estimators": classifier.n_estimators,
        "max_depth": classifier.max_depth,
        "class_weight": classifier.class_weight,
        "random_state": classifier.random_state,
        "test_size": float(os.getenv("TEST_SIZE", "0.2")),
    }

    model_path = get_model_path()
    metrics_path = Path(os.getenv("METRICS_PATH", DEFAULT_METRICS_PATH)).resolve()
    registered_model_name = os.getenv(
        "MLFLOW_REGISTERED_MODEL_NAME",
        "StudentPlacementRandomForest",
    )

    with mlflow.start_run(run_name=os.getenv("MLFLOW_RUN_NAME", "random-forest-training")):
        LOGGER.info("Training model")
        model.fit(processed.x_train, processed.y_train)
        metrics = evaluate_model(model, processed.x_test, processed.y_test)

        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        save_metrics(metrics, metrics_path)

        mlflow.log_params(params)
        mlflow.log_metrics(
            {
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
            }
        )
        mlflow.log_artifact(str(metrics_path), artifact_path="evaluation")
        mlflow.log_artifact(str(processed.train_path), artifact_path="processed_data")
        mlflow.log_artifact(str(processed.test_path), artifact_path="processed_data")
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=registered_model_name,
            input_example=processed.x_train.head(3),
        )

        LOGGER.info("Saved trained model to %s", model_path)
        LOGGER.info("Registered MLflow model as %s", registered_model_name)
        return metrics


def main() -> None:
    """CLI entrypoint for training."""

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    metrics = train_model()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
