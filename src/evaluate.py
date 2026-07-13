from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import DEFAULT_DATA_PATH, load_dataset, split_dataset
from src.features import prepare_features
from src.predict import PurchaseIntentPredictor


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_true_array = np.asarray(y_true).astype(int)
    y_pred = (y_score >= threshold).astype(int)

    try:
        roc_auc = float(roc_auc_score(y_true_array, y_score))
    except ValueError:
        roc_auc = float("nan")

    try:
        pr_auc = float(average_precision_score(y_true_array, y_score))
    except ValueError:
        pr_auc = float("nan")

    tn, fp, fn, tp = confusion_matrix(
        y_true_array,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": float(precision_score(y_true_array, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_array, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_array, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_saved_model(
    *,
    data_path: str | Path = DEFAULT_DATA_PATH,
    model_dir: str | Path = "models",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    df = load_dataset(data_path)
    _, test_df = split_dataset(df, test_size=test_size, random_state=random_state)

    predictor = PurchaseIntentPredictor(model_dir=model_dir)
    include_engineered = bool(predictor.metadata["include_engineered_features"])
    threshold = float(predictor.metadata["classification_threshold"])

    X_test, y_test = prepare_features(
        test_df,
        include_engineered=include_engineered,
        include_target=True,
    )
    transformed = predictor.preprocessor.transform(X_test)
    probabilities = predictor.model.predict_proba(transformed)[:, 1]
    return compute_classification_metrics(y_test, probabilities, threshold=threshold)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved purchase intent model.")
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    metrics = evaluate_saved_model(
        data_path=args.data_path,
        model_dir=args.model_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

