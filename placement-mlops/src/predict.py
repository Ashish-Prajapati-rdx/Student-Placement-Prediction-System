"""Prediction utilities for the placement model."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd

from src.preprocess import FEATURE_COLUMNS, PROJECT_ROOT

LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"


def get_model_path() -> Path:
    """Return model path from environment variables or defaults."""

    return Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH)).resolve()


@lru_cache(maxsize=1)
def load_model(model_path: Path | None = None) -> Any:
    """Load a trained model from disk."""

    path = model_path or get_model_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `python -m src.train` first."
        )

    LOGGER.info("Loading model from %s", path)
    return joblib.load(path)


def build_feature_frame(features: Mapping[str, float | int]) -> pd.DataFrame:
    """Build a single-row dataframe in the exact feature order used for training."""

    missing_features = sorted(set(FEATURE_COLUMNS) - set(features.keys()))
    if missing_features:
        raise ValueError(f"Missing prediction features: {missing_features}")

    return pd.DataFrame([{column: features[column] for column in FEATURE_COLUMNS}])


def predict_placement(features: Mapping[str, float | int]) -> dict[str, int | str]:
    """Predict placement status for one student."""

    model = load_model()
    feature_frame = build_feature_frame(features)
    prediction = int(model.predict(feature_frame)[0])
    result = "Placed" if prediction == 1 else "Not Placed"
    return {"prediction": prediction, "result": result}

