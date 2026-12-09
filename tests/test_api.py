from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


def test_health_check():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "enterprise-ai-service-agent",
        "version": "0.1.0",
    }


def test_openapi_schema_contains_health_endpoint():
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert "/health" in response.json()["paths"]


def test_unknown_endpoint_returns_not_found():
    response = client.get("/unknown")

    assert response.status_code == 404