# Online Purchase Intent Prediction System

Predict whether an e-commerce browsing session will end in a purchase using the UCI Online Shoppers Purchasing Intention dataset.

## Problem

E-commerce companies lose revenue when users browse products but leave before purchasing. This project predicts whether a shopping session will convert so a business could identify high-intent or at-risk sessions and trigger interventions such as reminders, discounts, or checkout UX improvements.

Target variable: `Revenue`

Positive class: `Revenue=True`, meaning the session ended in a purchase.

## Dataset

The project uses `data/online_shoppers_intention.csv`, copied from the UCI Online Shoppers Purchasing Intention dataset.

Expected dataset profile:

- 12,330 sessions
- Binary classification target
- Imbalanced classes: 10,422 non-purchase sessions and 1,908 purchase sessions
- Mix of numeric session behavior, categorical source/device fields, visitor type, month, and weekend flag

## Project Structure

```text
purchase-intent-ml-system/
  README.md
  data/
    online_shoppers_intention.csv
  notebooks/
    01_eda.ipynb
    02_modeling.ipynb
  src/
    data.py
    features.py
    train.py
    evaluate.py
    predict.py
  api/
    main.py
  models/
    model.pkl
    preprocessor.pkl
  tests/
    test_features.py
    test_predict.py
  requirements.txt
  Dockerfile
```

## Approach

The training pipeline:

1. Loads the CSV and normalizes boolean columns.
2. Uses a stratified train/test split to preserve class balance.
3. Builds preprocessing with median imputation and scaling for numeric features, plus one-hot encoding for categorical features.
4. Trains models on raw features and engineered features.
5. Compares Logistic Regression, Random Forest, HistGradientBoosting, and XGBoost when the native XGBoost runtime is available.
6. Selects the best model by PR-AUC, which is more informative than accuracy for this imbalanced problem.
7. Saves `models/model.pkl`, `models/preprocessor.pkl`, `models/metadata.json`, `models/metrics.csv`, and `models/feature_importance.csv`.

Engineered features:

- `total_duration`
- `total_pages`
- `avg_product_page_duration`
- `avg_session_page_duration`
- `product_page_share`
- `is_returning_visitor`
- `high_page_value`

## Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
python -m src.evaluate
pytest
```

macOS note: XGBoost requires the OpenMP runtime (`libomp`). If `python -m src.train` reports that XGBoost cannot be imported, install it with `brew install libomp`. The Dockerfile installs the equivalent Linux runtime (`libgomp1`) before training.

## Results

Latest local run: July 12, 2026. The training script writes the full table to `models/metrics.csv`.

| Model | Feature Set | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | Engineered | 0.925 | 0.737 | 0.681 | 0.660 | 0.670 |
| HistGradientBoosting | Engineered | 0.927 | 0.730 | 0.775 | 0.585 | 0.667 |
| HistGradientBoosting | Raw | 0.924 | 0.729 | 0.757 | 0.563 | 0.646 |
| Random Forest | Raw | 0.922 | 0.723 | 0.649 | 0.661 | 0.655 |
| Logistic Regression | Engineered | 0.920 | 0.659 | 0.806 | 0.526 | 0.637 |
| Logistic Regression | Raw | 0.893 | 0.622 | 0.743 | 0.491 | 0.591 |

The selected model is the engineered Random Forest because it had the highest PR-AUC.

Best model confusion matrix at threshold `0.5`:

|  | Predicted No Purchase | Predicted Purchase |
|---|---:|---:|
| Actual No Purchase | 1,950 | 134 |
| Actual Purchase | 122 | 260 |

Local XGBoost note: the XGBoost Python package installed, but this macOS environment was missing `libomp.dylib`. Homebrew could not install `libomp` because the local Xcode license has not been accepted. The code still supports XGBoost where that runtime exists, and trains the rest of the system without failing when it does not.

## Feature Importance

The training script writes model-specific feature importance to `models/feature_importance.csv`. For tree models this uses native feature importance. For Logistic Regression this uses absolute coefficient magnitude.

Top local Random Forest features:

| Feature | Importance |
|---|---:|
| `PageValues` | 0.168 |
| `high_page_value_False` | 0.145 |
| `high_page_value_True` | 0.142 |
| `ExitRates` | 0.056 |
| `ProductRelated_Duration` | 0.043 |
| `total_duration` | 0.040 |
| `ProductRelated` | 0.035 |
| `total_pages` | 0.034 |
| `avg_product_page_duration` | 0.032 |
| `BounceRates` | 0.032 |

Business questions this helps answer:

- Does `PageValues` dominate purchase intent?
- Do high bounce and exit rates hurt conversion probability?
- Are returning visitors more likely to purchase?
- Does weekend traffic behave differently from weekday traffic?
- Which month or traffic source categories matter most?

## API

Start the FastAPI service after training:

```bash
uvicorn api.main:app --reload
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Prediction request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "Weekend": false
  }'
```

Example response:

```json
{
  "purchase_probability": 0.73,
  "prediction": true,
  "risk_bucket": "high_intent"
}
```

The API logs every prediction with probability, class decision, and intent bucket for basic operational monitoring.

## Docker

```bash
docker build -t purchase-intent-api .
docker run -p 8000:8000 purchase-intent-api
```

The Docker build installs dependencies, trains the model from the included CSV, and serves the API.

## Limitations

- The dataset is session-level and does not include user history across sessions.
- The split is a random stratified split, not a time-based production validation split.
- The model does not estimate intervention uplift, only purchase probability.
- The API uses a fixed classification threshold of `0.5`; a production system should tune this threshold against business costs.
- Feature importance is model-specific and should not be interpreted as causal evidence.

## Future Improvements

- Add SHAP explanations for per-prediction interpretability.
- Add threshold tuning based on expected profit or intervention cost.
- Track inference drift and prediction distributions over time.
- Add a batch scoring job for daily remarketing workflows.
- Replace random split with a time-aware validation strategy if timestamped data is available.
