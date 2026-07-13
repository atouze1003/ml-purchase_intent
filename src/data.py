from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import TARGET_COLUMN, normalize_boolean_columns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "online_shoppers_intention.csv"


def load_dataset(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    return normalize_boolean_columns(df)


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    target_counts = df[TARGET_COLUMN].value_counts().to_dict()
    target_rate = df[TARGET_COLUMN].mean()
    return {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "missing_values": df.isna().sum().astype(int).to_dict(),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "class_counts": {str(key): int(value) for key, value in target_counts.items()},
        "positive_rate": float(target_rate),
    }


def split_dataset(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COLUMN],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

