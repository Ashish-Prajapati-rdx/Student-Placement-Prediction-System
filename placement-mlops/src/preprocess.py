"""Data loading, validation, and preprocessing utilities."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "placement.csv"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FEATURE_COLUMNS = [
    "cgpa",
    "aptitude_score",
    "communication_score",
    "projects_count",
    "internships_count",
]
TARGET_COLUMN = "placement_status"
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


@dataclass(frozen=True)
class ProcessedData:
    """Container for train/test splits used by the training pipeline."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_path: Path
    test_path: Path


def get_data_path() -> Path:
    """Return the raw dataset path from environment variables or defaults."""

    return Path(os.getenv("PLACEMENT_DATA_PATH", DEFAULT_DATA_PATH)).resolve()


def get_processed_dir() -> Path:
    """Return the processed dataset directory from environment variables or defaults."""

    return Path(os.getenv("PROCESSED_DATA_DIR", DEFAULT_PROCESSED_DIR)).resolve()


def load_dataset(data_path: Path | None = None) -> pd.DataFrame:
    """Load the placement dataset from CSV."""

    path = data_path or get_data_path()
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    LOGGER.info("Loading dataset from %s", path)
    return pd.read_csv(path)


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate required columns, missing values, and target values."""

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    missing_counts = df[REQUIRED_COLUMNS].isna().sum()
    missing_counts = missing_counts[missing_counts > 0]
    if not missing_counts.empty:
        raise ValueError(f"Dataset contains missing values: {missing_counts.to_dict()}")

    invalid_targets = sorted(set(df[TARGET_COLUMN].unique()) - {0, 1})
    if invalid_targets:
        raise ValueError(f"Target column contains invalid labels: {invalid_targets}")

    if df.empty:
        raise ValueError("Dataset is empty")


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce schema and return a clean dataframe ready for modeling."""

    validate_dataset(df)
    processed = df[REQUIRED_COLUMNS].copy()

    numeric_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    for column in numeric_columns:
        processed[column] = pd.to_numeric(processed[column], errors="raise")

    if not np.isfinite(processed[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Feature columns must contain finite numeric values")

    processed["projects_count"] = processed["projects_count"].astype(int)
    processed["internships_count"] = processed["internships_count"].astype(int)
    processed[TARGET_COLUMN] = processed[TARGET_COLUMN].astype(int)

    return processed


def split_and_save_data(
    df: pd.DataFrame,
    processed_dir: Path | None = None,
    test_size: float | None = None,
    random_state: int | None = None,
) -> ProcessedData:
    """Split data into train/test sets and save processed CSV artifacts."""

    output_dir = processed_dir or get_processed_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_test_size = test_size or float(os.getenv("TEST_SIZE", "0.2"))
    resolved_random_state = random_state or int(os.getenv("RANDOM_STATE", "42"))

    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=resolved_test_size,
        random_state=resolved_random_state,
        stratify=y,
    )

    train_df = x_train.copy()
    train_df[TARGET_COLUMN] = y_train
    test_df = x_test.copy()
    test_df[TARGET_COLUMN] = y_test

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    LOGGER.info("Saved processed train data to %s", train_path)
    LOGGER.info("Saved processed test data to %s", test_path)

    return ProcessedData(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        train_path=train_path,
        test_path=test_path,
    )


def run_preprocessing(data_path: Path | None = None) -> ProcessedData:
    """Run the full preprocessing pipeline."""

    raw_data = load_dataset(data_path)
    processed_data = preprocess_dataset(raw_data)
    return split_and_save_data(processed_data)


def main() -> None:
    """CLI entrypoint for preprocessing."""

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    run_preprocessing()


if __name__ == "__main__":
    main()
