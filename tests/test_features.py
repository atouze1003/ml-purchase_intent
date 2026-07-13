import numpy as np
import pandas as pd

from src.features import add_session_features, prepare_features


def test_add_session_features_handles_zero_product_pages():
    df = pd.DataFrame(
        [
            {
                "Administrative": 1,
                "Administrative_Duration": 10.0,
                "Informational": 1,
                "Informational_Duration": 5.0,
                "ProductRelated": 0,
                "ProductRelated_Duration": 0.0,
                "BounceRates": 0.1,
                "ExitRates": 0.2,
                "PageValues": 0.0,
                "SpecialDay": 0.0,
                "Month": "Nov",
                "OperatingSystems": 2,
                "Browser": 2,
                "Region": 1,
                "TrafficType": 3,
                "VisitorType": "Returning_Visitor",
                "Weekend": "FALSE",
                "Revenue": "FALSE",
            }
        ]
    )

    result = add_session_features(df)

    assert result.loc[0, "total_duration"] == 15.0
    assert result.loc[0, "total_pages"] == 2
    assert result.loc[0, "avg_product_page_duration"] == 0.0
    assert np.isfinite(result.loc[0, "avg_session_page_duration"])
    assert bool(result.loc[0, "is_returning_visitor"]) is True
    assert bool(result.loc[0, "high_page_value"]) is False


def test_prepare_features_returns_engineered_columns():
    df = pd.DataFrame(
        [
            {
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
                "Revenue": True,
            }
        ]
    )

    X, y = prepare_features(df, include_engineered=True, include_target=True)

    assert "total_duration" in X.columns
    assert "avg_product_page_duration" in X.columns
    assert y.iloc[0] == 1
