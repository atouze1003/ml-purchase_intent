from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import DEFAULT_DATA_PATH, load_dataset, split_dataset
from src.evaluate import compute_classification_metrics
from src.features import (
    BASE_CATEGORICAL_FEATURES,
    BASE_NUMERIC_FEATURES,
    MODEL_INPUT_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
    get_feature_columns,
    get_transformed_feature_names,
    prepare_features,
)

try:
    from xgboost import XGBClassifier
except Exception as exc:  # XGBoost can fail at import time if libomp is missing.
    XGBClassifier = None
    XGBOOST_IMPORT_ERROR = exc
else:
    XGBOOST_IMPORT_ERROR = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


def train_and_select_model(
    *,
    data_path: str | Path = DEFAULT_DATA_PATH,
    output_dir: str | Path = DEFAULT_MODEL_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
    write_artifacts: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = load_dataset(data_path)
    train_df, test_df = split_dataset(
        df,
        test_size=test_size,
        random_state=random_state,
    )

    records: list[dict[str, Any]] = []
    fitted_candidates: list[dict[str, Any]] = []

    for include_engineered in [False, True]:
        feature_set = "engineered" if include_engineered else "raw"
        X_train, y_train = prepare_features(
            train_df,
            include_engineered=include_engineered,
            include_target=True,
        )
        X_test, y_test = prepare_features(
            test_df,
            include_engineered=include_engineered,
            include_target=True,
        )

        for model_name, estimator in build_model_candidates(
            y_train,
            random_state=random_state,
        ).items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(include_engineered)),
                    ("model", estimator),
                ]
            )
            pipeline.fit(X_train, y_train)

            probabilities = pipeline.predict_proba(X_test)[:, 1]
            metrics = compute_classification_metrics(y_test, probabilities)
            record = {
                "model": model_name,
                "feature_set": feature_set,
                **metrics,
            }
            records.append(record)
            fitted_candidates.append(
                {
                    "model_name": model_name,
                    "feature_set": feature_set,
                    "include_engineered": include_engineered,
                    "pipeline": pipeline,
                    "metrics": metrics,
                    "X_test": X_test,
                    "y_test": y_test,
                }
            )

    results_df = pd.DataFrame(records).sort_values(
        by=["pr_auc", "roc_auc", "f1"],
        ascending=False,
    )
    best_record = results_df.iloc[0]
    best_candidate = next(
        candidate
        for candidate in fitted_candidates
        if candidate["model_name"] == best_record["model"]
        and candidate["feature_set"] == best_record["feature_set"]
    )

    metadata = build_metadata(
        best_candidate=best_candidate,
        results_df=results_df,
        data_path=data_path,
        test_size=test_size,
        random_state=random_state,
    )

    if write_artifacts:
        save_artifacts(
            best_candidate=best_candidate,
            results_df=results_df,
            metadata=metadata,
            output_dir=output_dir,
        )

    return results_df, metadata


def build_model_candidates(
    y_train: pd.Series,
    *,
    random_state: int,
) -> dict[str, Any]:
    models: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=350,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=0.05,
            class_weight="balanced",
            random_state=random_state,
        ),
    }

    if XGBClassifier is not None:
        positive_count = int(np.sum(y_train == 1))
        negative_count = int(np.sum(y_train == 0))
        scale_pos_weight = negative_count / max(positive_count, 1)
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
        )
    elif XGBOOST_IMPORT_ERROR is not None:
        print(f"Skipping XGBoost: {_short_error(XGBOOST_IMPORT_ERROR)}")

    return models


def build_metadata(
    *,
    best_candidate: dict[str, Any],
    results_df: pd.DataFrame,
    data_path: str | Path,
    test_size: float,
    random_state: int,
) -> dict[str, Any]:
    numeric_features, categorical_features = get_feature_columns(
        best_candidate["include_engineered"]
    )
    best_metrics = best_candidate["metrics"]

    return {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_path": str(data_path),
        "target": TARGET_COLUMN,
        "positive_class": "Revenue=True",
        "selection_metric": "pr_auc",
        "classification_threshold": 0.5,
        "best_model": best_candidate["model_name"],
        "best_feature_set": best_candidate["feature_set"],
        "include_engineered_features": bool(best_candidate["include_engineered"]),
        "input_columns": MODEL_INPUT_COLUMNS,
        "base_numeric_features": BASE_NUMERIC_FEATURES,
        "base_categorical_features": BASE_CATEGORICAL_FEATURES,
        "model_numeric_features": numeric_features,
        "model_categorical_features": categorical_features,
        "test_size": float(test_size),
        "random_state": int(random_state),
        "best_metrics": _json_ready(best_metrics),
        "leaderboard": _json_ready(results_df.to_dict(orient="records")),
    }


def save_artifacts(
    *,
    best_candidate: dict[str, Any],
    results_df: pd.DataFrame,
    metadata: dict[str, Any],
    output_dir: str | Path,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    pipeline: Pipeline = best_candidate["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    joblib.dump(model, output_path / "model.pkl")
    joblib.dump(preprocessor, output_path / "preprocessor.pkl")

    results_df.to_csv(output_path / "metrics.csv", index=False)
    with (output_path / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(_json_ready(results_df.to_dict(orient="records")), file, indent=2)
    with (output_path / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    best_metrics = best_candidate["metrics"]
    confusion = pd.DataFrame(
        [[best_metrics["tn"], best_metrics["fp"]], [best_metrics["fn"], best_metrics["tp"]]],
        index=["actual_no_purchase", "actual_purchase"],
        columns=["predicted_no_purchase", "predicted_purchase"],
    )
    confusion.to_csv(output_path / "confusion_matrix.csv")

    feature_names = get_transformed_feature_names(preprocessor)
    transformed_test = preprocessor.transform(best_candidate["X_test"])
    feature_importance = extract_feature_importance(
        model,
        feature_names,
        transformed_X=transformed_test,
        y=best_candidate["y_test"],
    )
    feature_importance.to_csv(output_path / "feature_importance.csv", index=False)


def extract_feature_importance(
    model: Any,
    feature_names: list[str],
    *,
    transformed_X: np.ndarray | None = None,
    y: pd.Series | None = None,
) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        importance_type = "model_feature_importance"
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_[0], dtype=float))
        importance_type = "absolute_coefficient"
    elif transformed_X is not None and y is not None:
        result = permutation_importance(
            model,
            transformed_X,
            y,
            scoring="average_precision",
            n_repeats=5,
            random_state=42,
            n_jobs=-1,
        )
        values = np.asarray(result.importances_mean, dtype=float)
        importance_type = "permutation_importance_pr_auc"
    else:
        values = np.zeros(len(feature_names), dtype=float)
        importance_type = "unavailable"

    if len(values) != len(feature_names):
        values = np.resize(values, len(feature_names))

    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": values,
                "importance_type": importance_type,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _short_error(error: Exception) -> str:
    message = str(error).strip().splitlines()
    return message[0] if message else error.__class__.__name__


def main() -> None:
    parser = argparse.ArgumentParser(description="Train purchase intent classifiers.")
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    results_df, metadata = train_and_select_model(
        data_path=args.data_path,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        write_artifacts=True,
    )

    print(results_df.to_string(index=False))
    print(
        f"\nSaved best model: {metadata['best_model']} "
        f"({metadata['best_feature_set']} features)"
    )


if __name__ == "__main__":
    main()
