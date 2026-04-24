from pathlib import Path

import pandas as pd

from src.modeling import run_training
from src.preprocessing import LEAKAGE_COLUMNS, get_feature_columns, preprocess_orders


def build_sample_dataset(num_rows: int = 30) -> pd.DataFrame:
    rows = []
    for index in range(num_rows):
        is_positive = 1 if index % 5 == 0 else 0
        rows.append(
            {
                "title": f"Project {index}",
                "description": (
                    "Need website automation and analytics integration"
                    if is_positive
                    else "Need design support and content update"
                ),
                "category": "Web" if is_positive else "Design",
                "platform": "Profi" if index % 2 == 0 else "Kwork",
                "source": "Email" if index % 3 == 0 else "Telegram",
                "responded": is_positive,
                "client_replied": is_positive,
                "moved_to_crm": 0,
                "closed_lost": 0,
                "outreach_count": is_positive,
            }
        )
    return pd.DataFrame(rows)


def test_preprocessing_handles_minimal_dataframe():
    raw = pd.DataFrame(
        {
            "title": ["Landing page"],
            "description": ["Need fast MVP"],
            "category": ["Web"],
            "platform": ["Profi"],
            "source": ["Email"],
            "responded": [1],
        }
    )

    processed = preprocess_orders(raw)

    assert "text" in processed.columns
    assert processed.iloc[0]["text"] == "Landing page Need fast MVP"


def test_leakage_columns_are_excluded_from_features():
    processed = preprocess_orders(build_sample_dataset())
    feature_columns = get_feature_columns(processed)

    assert all(column not in feature_columns for column in LEAKAGE_COLUMNS)
    assert "client_replied" not in processed.columns


def test_training_creates_expected_artifacts(tmp_path: Path):
    dataset = build_sample_dataset()
    dataset_path = tmp_path / "orders_dataset.csv"
    model_dir = tmp_path / "models"
    processed_dir = tmp_path / "processed"
    dataset.to_csv(dataset_path, index=False)

    result = run_training(
        data_path=dataset_path,
        model_dir=model_dir,
        processed_dir=processed_dir,
        max_features=50,
        min_df=1,
    )

    expected_paths = {
        "best_model",
        "tfidf_vectorizer",
        "metrics",
        "best_model_summary",
        "confusion_matrix",
    }

    assert expected_paths == set(result["artifact_paths"].keys())
    assert all(path.exists() for path in result["artifact_paths"].values())

    metrics_df = pd.read_csv(result["artifact_paths"]["metrics"])
    assert {"f1", "precision", "recall"}.issubset(metrics_df.columns)
