from pathlib import Path

import pytest

from src.predict import PurchaseIntentPredictor, risk_bucket


SAMPLE_PAYLOAD = {
    "Administrative": 2,
    "Administrative_Duration": 50.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 20,
    "ProductRelated_Duration": 900.0,
    "BounceRates": 0.02,
    "ExitRates": 0.05,
    "PageValues": 15.4,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 3,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def test_risk_bucket_thresholds():
    assert risk_bucket(0.80) == "high_intent"
    assert risk_bucket(0.50) == "medium_intent"
    assert risk_bucket(0.20) == "low_intent"
    assert risk_bucket(0.05) == "unlikely_intent"


@pytest.mark.skipif(
    not (Path("models/model.pkl").exists() and Path("models/preprocessor.pkl").exists()),
    reason="trained model artifacts are not available",
)
def test_predictor_returns_expected_response_shape():
    predictor = PurchaseIntentPredictor(model_dir="models")

    result = predictor.predict_one(SAMPLE_PAYLOAD)

    assert 0.0 <= result["purchase_probability"] <= 1.0
    assert isinstance(result["prediction"], bool)
    assert result["risk_bucket"] in {
        "high_intent",
        "medium_intent",
        "low_intent",
        "unlikely_intent",
    }

