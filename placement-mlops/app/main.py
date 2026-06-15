"""FastAPI service for Student Placement Prediction."""

from __future__ import annotations

import logging
import os
from typing import Annotated

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from src.predict import predict_placement

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
LOGGER = logging.getLogger(__name__)

app = FastAPI(
    title="Student Placement Prediction System",
    description="Production-ready API for predicting student placement outcomes.",
    version="1.0.0",
)


class PlacementRequest(BaseModel):
    """Validated prediction request payload."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "cgpa": 8.5,
                "aptitude_score": 85,
                "communication_score": 80,
                "projects_count": 3,
                "internships_count": 1,
            }
        },
    )

    cgpa: Annotated[float, Field(ge=0.0, le=10.0)]
    aptitude_score: Annotated[float, Field(ge=0.0, le=100.0)]
    communication_score: Annotated[float, Field(ge=0.0, le=100.0)]
    projects_count: Annotated[int, Field(ge=0, le=50)]
    internships_count: Annotated[int, Field(ge=0, le=20)]


class PredictionResponse(BaseModel):
    """Prediction response payload."""

    prediction: int
    result: str


class HealthResponse(BaseModel):
    """Health response payload."""

    status: str


@app.get("/health", response_model=HealthResponse, tags=["health"])
def health() -> dict[str, str]:
    """Return service health status."""

    return {"status": "healthy"}


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["prediction"],
)
def predict(request: PlacementRequest) -> dict[str, int | str]:
    """Predict whether a student will be placed."""

    try:
        features = request.model_dump()
        prediction = predict_placement(features)
        LOGGER.info("Prediction generated for payload=%s result=%s", features, prediction)
        return prediction
    except FileNotFoundError as exc:
        LOGGER.exception("Model artifact is unavailable")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        LOGGER.exception("Invalid prediction payload")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        LOGGER.exception("Unexpected prediction failure")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed",
        ) from exc

