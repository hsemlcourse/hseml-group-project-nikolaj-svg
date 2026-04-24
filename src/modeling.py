from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.preprocessing import (
    PROJECT_ROOT,
    RANDOM_STATE,
    TARGET_COLUMN,
    get_categorical_feature_columns,
    load_preprocessed_orders,
    split_train_validation_test,
)

MODEL_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TEXT_COLUMN = "text"
THRESHOLDS = np.round(np.arange(0.1, 1.0, 0.1), 2)


def sparse_to_dense(matrix):
    if hasattr(matrix, "toarray"):
        return matrix.toarray()
    return np.asarray(matrix)


def build_feature_transformer(
    categorical_columns: list[str],
    max_features: int = 5000,
    min_df: int = 2,
) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=min_df),
                TEXT_COLUMN,
            ),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ],
        remainder="drop",
    )


def build_dense_feature_transformer(
    categorical_columns: list[str],
    max_features: int = 5000,
    min_df: int = 2,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", build_feature_transformer(categorical_columns, max_features=max_features, min_df=min_df)),
            ("to_dense", FunctionTransformer(sparse_to_dense, accept_sparse=True)),
        ]
    )


def build_models(
    categorical_columns: list[str],
    random_state: int = RANDOM_STATE,
    max_features: int = 5000,
    min_df: int = 2,
) -> dict[str, Pipeline]:
    sparse_features = build_feature_transformer(categorical_columns, max_features=max_features, min_df=min_df)
    dense_features = build_dense_feature_transformer(categorical_columns, max_features=max_features, min_df=min_df)

    return {
        "DummyClassifier": Pipeline(
            steps=[
                ("features", sparse_features),
                ("model", DummyClassifier(strategy="prior")),
            ]
        ),
        "LogisticRegression": Pipeline(
            steps=[
                ("features", sparse_features),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=random_state,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "RandomForestClassifier": Pipeline(
            steps=[
                ("features", sparse_features),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        random_state=random_state,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "GradientBoostingClassifier": Pipeline(
            steps=[
                ("features", dense_features),
                ("model", GradientBoostingClassifier(random_state=random_state)),
            ]
        ),
    }


def has_predict_proba(model: Pipeline) -> bool:
    return hasattr(model, "predict_proba")


def choose_best_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, float]:
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype(int)
        current_f1 = f1_score(y_true, predictions, zero_division=0)
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = float(threshold)

    return best_threshold, best_f1


def get_probability_scores(model: Pipeline, features: pd.DataFrame) -> np.ndarray | None:
    if not has_predict_proba(model):
        return None
    probabilities = model.predict_proba(features)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        return None
    return probabilities[:, 1]


def evaluate_model(
    model_name: str,
    model: Pipeline,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, float | str | None], np.ndarray]:
    best_threshold = None
    roc_auc = None

    validation_probabilities = get_probability_scores(model, x_validation)
    test_probabilities = get_probability_scores(model, x_test)

    if validation_probabilities is not None and test_probabilities is not None:
        best_threshold, _ = choose_best_threshold(y_validation, validation_probabilities)
        test_predictions = (test_probabilities >= best_threshold).astype(int)
        if len(np.unique(y_test)) > 1:
            roc_auc = roc_auc_score(y_test, test_probabilities)
    else:
        test_predictions = model.predict(x_test)

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, test_predictions),
        "precision": precision_score(y_test, test_predictions, zero_division=0),
        "recall": recall_score(y_test, test_predictions, zero_division=0),
        "f1": f1_score(y_test, test_predictions, zero_division=0),
        "roc_auc": roc_auc,
        "best_threshold": best_threshold,
    }
    return metrics, test_predictions


def train_models(
    data_path: str | Path | None = None,
    random_state: int = RANDOM_STATE,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    max_features: int = 5000,
    min_df: int = 2,
):
    df = load_preprocessed_orders(data_path)
    categorical_columns = get_categorical_feature_columns(df)
    x_train, x_validation, x_test, y_train, y_validation, y_test = split_train_validation_test(
        df,
        random_state=random_state,
        test_size=test_size,
        validation_size=validation_size,
    )

    model_builders = build_models(
        categorical_columns=categorical_columns,
        random_state=random_state,
        max_features=max_features,
        min_df=min_df,
    )

    fitted_models: dict[str, Pipeline] = {}
    test_predictions: dict[str, np.ndarray] = {}
    rows: list[dict[str, float | str | None]] = []

    for model_name, pipeline in model_builders.items():
        fitted_pipeline = clone(pipeline)
        fitted_pipeline.fit(x_train, y_train)
        metrics, predictions = evaluate_model(
            model_name=model_name,
            model=fitted_pipeline,
            x_validation=x_validation,
            y_validation=y_validation,
            x_test=x_test,
            y_test=y_test,
        )
        rows.append(metrics)
        fitted_models[model_name] = fitted_pipeline
        test_predictions[model_name] = predictions

    metrics_df = (
        pd.DataFrame(rows)
        .sort_values(by=["f1", "recall", "precision", "accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    best_model_name = metrics_df.loc[0, "model"]
    best_model = fitted_models[best_model_name]
    best_predictions = test_predictions[best_model_name]

    return {
        "metrics": metrics_df,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "best_predictions": best_predictions,
        "y_test": y_test.reset_index(drop=True),
        "categorical_columns": categorical_columns,
        "feature_columns": list(x_train.columns),
        "dataset_shape": df.shape,
        "train_shape": x_train.shape,
        "validation_shape": x_validation.shape,
        "test_shape": x_test.shape,
        "positive_rate": float(df[TARGET_COLUMN].mean()),
    }


def extract_tfidf_vectorizer(pipeline: Pipeline) -> TfidfVectorizer:
    features_step = pipeline.named_steps["features"]
    if isinstance(features_step, Pipeline):
        transformer = features_step.named_steps["features"]
    else:
        transformer = features_step
    return transformer.named_transformers_["text"]


def build_confusion_matrix_frame(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    )


def save_artifacts(
    result: dict[str, object],
    model_dir: Path = MODEL_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, Path]:
    model_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    best_model = result["best_model"]
    metrics_df = result["metrics"]
    best_model_name = result["best_model_name"]
    confusion_df = build_confusion_matrix_frame(result["y_test"], result["best_predictions"])
    vectorizer = extract_tfidf_vectorizer(best_model)

    artifact_paths = {
        "best_model": (model_dir / "best_response_model.joblib").resolve(),
        "tfidf_vectorizer": (model_dir / "tfidf_vectorizer.joblib").resolve(),
        "metrics": (processed_dir / "cp1_model_metrics.csv").resolve(),
        "best_model_summary": (processed_dir / "cp1_best_model.txt").resolve(),
        "confusion_matrix": (processed_dir / "cp1_confusion_matrix.csv").resolve(),
    }

    joblib.dump(best_model, artifact_paths["best_model"])
    joblib.dump(vectorizer, artifact_paths["tfidf_vectorizer"])
    metrics_df.to_csv(artifact_paths["metrics"], index=False)
    confusion_df.to_csv(artifact_paths["confusion_matrix"])
    artifact_paths["best_model_summary"].write_text(
        f"best_model={best_model_name}\n",
        encoding="utf-8",
    )

    missing = [str(path) for path in artifact_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Artifacts were not created: {missing}")

    return artifact_paths


def run_training(
    data_path: str | Path | None = None,
    random_state: int = RANDOM_STATE,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    max_features: int = 5000,
    min_df: int = 2,
    model_dir: Path = MODEL_DIR,
    processed_dir: Path = PROCESSED_DIR,
):
    result = train_models(
        data_path=data_path,
        random_state=random_state,
        test_size=test_size,
        validation_size=validation_size,
        max_features=max_features,
        min_df=min_df,
    )
    artifact_paths = save_artifacts(result, model_dir=model_dir, processed_dir=processed_dir)
    result["artifact_paths"] = artifact_paths
    return result
