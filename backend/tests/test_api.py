from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"
    assert response.json()["project"] == "Landslide Early Warning System"


def test_health():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["timestamp"]


def test_cors():
    for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        response = client.get("/api/v1/health", headers={"Origin": origin})
        assert response.headers["access-control-allow-origin"] == origin
    response = client.get("/api/v1/health", headers={"Origin": "https://example.org"})
    assert "access-control-allow-origin" not in response.headers


def test_integration_status_is_not_a_prediction():
    response = client.get("/api/v1/integration/status")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["decision_demo_script_present"], bool)
    assert all(data[key] is False for key in (
        "static_model_connected", "dynamic_model_connected", "decision_engine_connected",
        "weather_connected", "sensors_connected", "operational_warning_supported",
        "hardware_control_supported",
    ))


def test_no_prediction_or_hardware_route():
    assert client.post("/api/v1/screening", json={}).status_code == 404
    assert client.post("/api/v1/hardware", json={}).status_code == 404
