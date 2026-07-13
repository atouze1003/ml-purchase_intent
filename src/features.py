from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "Revenue"
PAGE_VALUE_THRESHOLD = 0.0

BASE_NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

BASE_CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

ENGINEERED_NUMERIC_FEATURES = [
    "total_duration",
    "total_pages",
    "avg_product_page_duration",
    "avg_session_page_duration",
    "product_page_share",
]

ENGINEERED_CATEGORICAL_FEATURES = [
    "is_returning_visitor",
    "high_page_value",
]

MODEL_INPUT_COLUMNS = BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES
BOOLEAN_COLUMNS = ["Weekend", TARGET_COLUMN]


def normalize_boolean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize TRUE/FALSE-like values to booleans for known boolean columns."""
    normalized = df.copy()
    for column in BOOLEAN_COLUMNS:
        if column in normalized.columns:
            normalized[column] = normalized[column].map(_coerce_bool)
    return normalized


def add_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add session-level features used by the engineered model variants."""
    featured = normalize_boolean_columns(df)

    featured["total_duration"] = (
        featured["Administrative_Duration"]
        + featured["Informational_Duration"]
        + featured["ProductRelated_Duration"]
    )
    featured["total_pages"] = (
        featured["Administrative"]
        + featured["Informational"]
        + featured["ProductRelated"]
    )
    featured["avg_product_page_duration"] = _safe_divide(
        featured["ProductRelated_Duration"],
        featured["ProductRelated"],
    )
    featured["avg_session_page_duration"] = _safe_divide(
        featured["total_duration"],
        featured["total_pages"],
    )
    featured["product_page_share"] = _safe_divide(
        featured["ProductRelated"],
        featured["total_pages"],
    )
    featured["is_returning_visitor"] = (
        featured["VisitorType"].astype(str) == "Returning_Visitor"
    )
    featured["high_page_value"] = featured["PageValues"] > PAGE_VALUE_THRESHOLD

    return featured


def prepare_features(
    df: pd.DataFrame,
    *,
    include_engineered: bool = True,
    include_target: bool = True,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Return model-ready X/y frames with optional engineered features."""
    required_columns = list(MODEL_INPUT_COLUMNS)
    if include_target:
        required_columns.append(TARGET_COLUMN)
    _require_columns(df.columns, required_columns)

    working = add_session_features(df) if include_engineered else normalize_boolean_columns(df)
    numeric_features, categorical_features = get_feature_columns(include_engineered)
    selected_columns = numeric_features + categorical_features

    X = working[selected_columns].copy()
    y = None
    if include_target:
        y = working[TARGET_COLUMN].astype(bool).astype(int)
    return X, y


def get_feature_columns(include_engineered: bool = True) -> tuple[list[str], list[str]]:
    numeric_features = list(BASE_NUMERIC_FEATURES)
    categorical_features = list(BASE_CATEGORICAL_FEATURES)

    if include_engineered:
        numeric_features.extend(ENGINEERED_NUMERIC_FEATURES)
        categorical_features.extend(ENGINEERED_CATEGORICAL_FEATURES)

    return numeric_features, categorical_features


def build_preprocessor(include_engineered: bool = True) -> ColumnTransformer:
    numeric_features, categorical_features = get_feature_columns(include_engineered)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return [str(name) for name in preprocessor.get_feature_names_out()]


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> np.ndarray:
    numerator_values = numerator.astype(float).to_numpy()
    denominator_values = denominator.astype(float).to_numpy()
    return np.divide(
        numerator_values,
        denominator_values,
        out=np.zeros_like(numerator_values, dtype=float),
        where=denominator_values != 0,
    )


def _coerce_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, (float, np.floating)) and value in (0.0, 1.0):
        return bool(value)

    text = str(value).strip().lower()
    if text in {"true", "t", "1", "yes", "y"}:
        return True
    if text in {"false", "f", "0", "no", "n"}:
        return False

    raise ValueError(f"Could not coerce value to boolean: {value!r}")


def _require_columns(actual_columns: Iterable[str], required_columns: Iterable[str]) -> None:
    actual = set(actual_columns)
    missing = [column for column in required_columns if column not in actual]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

