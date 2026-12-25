from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_simulate_endpoint_validation_error():
    # simulations=5 is below the minimum of 100 defined in Pydantic
    response = client.post("/simulate", json={"ticker": "RELIANCE.NS", "simulations": 5})
    assert response.status_code == 422


@patch("app.main.fetch_stock_data")
def test_simulate_endpoint_success(mock_fetch):
    # Return a small fake DataFrame so the test runs fast and offline
    mock_fetch.return_value = pd.DataFrame(
        {
            "Close": [100.0, 102.0, 101.0, 105.0, 107.0],
            "log_return": [0.01, 0.0198, -0.0098, 0.0388, 0.0189],
        }
    )

    response = client.post(
        "/simulate",
        json={"ticker": "RELIANCE.NS", "days": 30, "simulations": 200},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["ticker"] == "RELIANCE.NS"
    assert "risk_report" in data
    assert "var_95" in data["risk_report"]
