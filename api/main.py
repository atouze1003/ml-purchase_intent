from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.predict import PurchaseIntentPredictor


logger = logging.getLogger("purchase_intent_api")
logging.basicConfig(level=logging.INFO)


class SessionFeatures(BaseModel):
    Administrative: int = Field(..., ge=0)
    Administrative_Duration: float = Field(..., ge=0)
    Informational: int = Field(..., ge=0)
    Informational_Duration: float = Field(..., ge=0)
    ProductRelated: int = Field(..., ge=0)
    ProductRelated_Duration: float = Field(..., ge=0)
    BounceRates: float = Field(..., ge=0, le=1)
    ExitRates: float = Field(..., ge=0, le=1)
    PageValues: float = Field(..., ge=0)
    SpecialDay: float = Field(..., ge=0, le=1)
    Month: str
    OperatingSystems: int = Field(..., ge=0)
    Browser: int = Field(..., ge=0)
    Region: int = Field(..., ge=0)
    TrafficType: int = Field(..., ge=0)
    VisitorType: str
    Weekend: bool


class PredictionResponse(BaseModel):
    purchase_probability: float
    prediction: bool
    risk_bucket: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = PurchaseIntentPredictor()
        app.state.model_error = None
        logger.info("model_loaded")
    except FileNotFoundError as exc:
        app.state.predictor = None
        app.state.model_error = str(exc)
        logger.warning("model_artifacts_missing: %s", exc)
    yield


app = FastAPI(
    title="Online Purchase Intent Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    predictor = request.app.state.predictor
    return {
        "status": "ok" if predictor is not None else "model_unavailable",
        "model_loaded": predictor is not None,
        "model_error": request.app.state.model_error,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: SessionFeatures, request: Request) -> PredictionResponse:
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not available. Run `python -m src.train` first.",
        )

    result = predictor.predict_one(features.model_dump())
    logger.info(
        "prediction_generated probability=%.4f prediction=%s bucket=%s",
        result["purchase_probability"],
        result["prediction"],
        result["risk_bucket"],
    )
    return PredictionResponse(**result)

