import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


# 1. Test application health
def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# 2. Test a valid prediction
def test_prediction():
    response = client.post(
        "/predict",
        json={"distance": 10, "packages": 5}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["delivery_time"] == pytest.approx(
        50.24, abs=0.01
    )

    assert data["unit"] == "minutes"
    assert data["model_version"] == 1


# 3. Test invalid inputs
@pytest.mark.parametrize("payload", [
    {"distance": -10, "packages": 5},
    {"distance": 31, "packages": 5},
    {"distance": 10, "packages": 0},
    {"distance": 10, "packages": 11},
    {"distance": 10}
])
def test_invalid_input(payload):

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422
