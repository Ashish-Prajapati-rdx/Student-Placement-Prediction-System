"""API tests for the Student Placement Prediction service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)


def test_health_endpoint() -> None:
    """Health endpoint should report healthy status."""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_prediction_endpoint(monkeypatch) -> None:
    """Prediction endpoint should return the service response schema."""

    def fake_predict(features: dict[str, float | int]) -> dict[str, int | str]:
        assert features == {
            "cgpa": 8.5,
            "aptitude_score": 85.0,
            "communication_score": 80.0,
            "projects_count": 3,
            "internships_count": 1,
        }
        return {"prediction": 1, "result": "Placed"}

    monkeypatch.setattr(main, "predict_placement", fake_predict)

    response = client.post(
        "/predict",
        json={
            "cgpa": 8.5,
            "aptitude_score": 85,
            "communication_score": 80,
            "projects_count": 3,
            "internships_count": 1,
        },
    )

    assert response.status_code == 200
    assert response.json() == {"prediction": 1, "result": "Placed"}


def test_prediction_endpoint_invalid_input() -> None:
    """Prediction endpoint should reject invalid payloads."""

    response = client.post(
        "/predict",
        json={
            "cgpa": 12.0,
            "aptitude_score": 85,
            "communication_score": 80,
            "projects_count": 3,
            "internships_count": 1,
        },
    )

    assert response.status_code == 422

