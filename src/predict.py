from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features import prepare_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


class PurchaseIntentPredictor:
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> None:
        model_path = Path(model_dir)
        self.model = joblib.load(model_path / "model.pkl")
        self.preprocessor = joblib.load(model_path / "preprocessor.pkl")
        with (model_path / "metadata.json").open("r", encoding="utf-8") as file:
            self.metadata = json.load(file)

    def predict_one(self, payload: dict[str, Any]) -> dict[str, Any]:
        predictions = self.predict_frame(pd.DataFrame([payload]))
        result = predictions.iloc[0].to_dict()
        return {
            "purchase_probability": float(result["purchase_probability"]),
            "prediction": bool(result["prediction"]),
            "risk_bucket": str(result["risk_bucket"]),
        }

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        include_engineered = bool(self.metadata["include_engineered_features"])
        threshold = float(self.metadata["classification_threshold"])

        X, _ = prepare_features(
            df,
            include_engineered=include_engineered,
            include_target=False,
        )
        transformed = self.preprocessor.transform(X)
        probabilities = self.model.predict_proba(transformed)[:, 1]

        return pd.DataFrame(
            {
                "purchase_probability": probabilities,
                "prediction": probabilities >= threshold,
                "risk_bucket": [risk_bucket(probability) for probability in probabilities],
            }
        )


def risk_bucket(probability: float) -> str:
    if probability >= 0.70:
        return "high_intent"
    if probability >= 0.40:
        return "medium_intent"
    if probability >= 0.15:
        return "low_intent"
    return "unlikely_intent"


def predict(payload: dict[str, Any], model_dir: str | Path = DEFAULT_MODEL_DIR) -> dict[str, Any]:
    return PurchaseIntentPredictor(model_dir=model_dir).predict_one(payload)

