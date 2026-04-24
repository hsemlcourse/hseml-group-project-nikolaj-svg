from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TARGET_COLUMN = "responded"
TEXT_SOURCE_COLUMNS = ["title", "description"]
BASE_CATEGORICAL_COLUMNS = ["category", "platform", "source"]
LEAKAGE_COLUMNS = ["client_replied", "moved_to_crm", "closed_lost", "outreach_count"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_orders_path(path: str | Path | None = None) -> Path:
    """Resolve the dataset path without hardcoded absolute paths."""
    if path is not None:
        candidate = Path(path).expanduser().resolve()
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Orders dataset was not found at: {candidate}")

    candidates: Iterable[Path] = (
        PROJECT_ROOT / "data" / "raw" / "orders_dataset.csv",
        PROJECT_ROOT.parent / "orders_dataset.csv",
        PROJECT_ROOT / "orders_dataset.csv",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Orders dataset was not found. Place it into data/raw/orders_dataset.csv "
        "or next to the repository as orders_dataset.csv."
    )


def _required_columns(columns: Iterable[str]) -> list[str]:
    columns = list(columns)
    keep_columns = set(TEXT_SOURCE_COLUMNS + BASE_CATEGORICAL_COLUMNS + [TARGET_COLUMN] + LEAKAGE_COLUMNS)
    return [column for column in columns if column in keep_columns]


def load_orders_dataset(path: str | Path | None = None) -> pd.DataFrame:
    dataset_path = resolve_orders_path(path)
    columns = pd.read_csv(dataset_path, nrows=0).columns.tolist()
    return pd.read_csv(dataset_path, usecols=_required_columns(columns))


def get_categorical_feature_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in BASE_CATEGORICAL_COLUMNS if column in df.columns]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    return ["text", *get_categorical_feature_columns(df)]


def preprocess_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Build model-ready features and exclude post-decision leakage columns."""
    prepared = df.copy()

    for column in TEXT_SOURCE_COLUMNS:
        if column not in prepared.columns:
            prepared[column] = ""

    prepared = prepared.dropna(subset=[TARGET_COLUMN]).drop_duplicates().reset_index(drop=True)

    for column in TEXT_SOURCE_COLUMNS:
        prepared[column] = prepared[column].fillna("").astype(str).str.strip()

    prepared = prepared[(prepared["title"] != "") & (prepared["description"] != "")].copy()

    for column in get_categorical_feature_columns(prepared):
        prepared[column] = prepared[column].fillna("unknown").astype(str).str.strip()
        prepared.loc[prepared[column] == "", column] = "unknown"

    prepared[TARGET_COLUMN] = prepared[TARGET_COLUMN].astype(int)
    prepared["text"] = (prepared["title"] + " " + prepared["description"]).str.strip()

    feature_columns = get_feature_columns(prepared)
    return prepared[feature_columns + [TARGET_COLUMN]]


def load_preprocessed_orders(path: str | Path | None = None) -> pd.DataFrame:
    return preprocess_orders(load_orders_dataset(path))


def split_train_validation_test(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
    test_size: float = 0.2,
    validation_size: float = 0.2,
):
    features = df[get_feature_columns(df)]
    target = df[TARGET_COLUMN]

    x_train_full, x_test, y_train_full, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_full,
        y_train_full,
        test_size=validation_size,
        random_state=random_state,
        stratify=y_train_full,
    )

    return x_train, x_validation, x_test, y_train, y_validation, y_test


def prepare_train_validation_test_split(
    path: str | Path | None = None,
    random_state: int = RANDOM_STATE,
    test_size: float = 0.2,
    validation_size: float = 0.2,
):
    df = load_preprocessed_orders(path)
    return split_train_validation_test(
        df,
        random_state=random_state,
        test_size=test_size,
        validation_size=validation_size,
    )
