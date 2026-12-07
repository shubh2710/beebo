"""BRAIN's /health response must validate against the shared schema BODY will use."""

from fastapi.testclient import TestClient

from brain.main import create_app
from shared.schemas import HealthResponse


def test_health_matches_shared_schema() -> None:
    with TestClient(create_app()) as client:
        payload = client.get("/health").json()
    parsed = HealthResponse.model_validate(payload)
    assert parsed.status == "ok"
