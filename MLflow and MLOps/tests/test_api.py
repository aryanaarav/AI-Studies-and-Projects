from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_predict_endpoint():
    response = client.post("/predict", json={"features": [0.2, 0.5, 0.8]})
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert data["prediction"] == 0.5
