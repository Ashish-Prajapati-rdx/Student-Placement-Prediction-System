"""Evaluation helpers for placement prediction models."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, run_preprocessing
from src.predict import load_model

LOGGER = logging.getLogger(__name__)


def compute_metrics(y_true: pd.Series, y_pred: Any) -> dict[str, Any]:
    """Compute binary-classification metrics."""

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def evaluate_model(model: Any, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Evaluate a fitted model on test features and labels."""

    predictions = model.predict(x_test)
    metrics = compute_metrics(y_test, predictions)
    LOGGER.info("Evaluation metrics: %s", metrics)
    return metrics


def evaluate_from_processed_data(model_path: Path | None = None) -> dict[str, Any]:
    """Evaluate a saved model using processed test data, creating it if needed."""

    processed = run_preprocessing()
    model = load_model(model_path)
    return evaluate_model(model, processed.x_test, processed.y_test)


def main() -> None:
    """CLI entrypoint for model evaluation."""

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    metrics = evaluate_from_processed_data()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

