from tests.conftest import EMPTY_MESSAGE, UNABLE_MESSAGE


def test_health_reports_a_loaded_model(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_health_reports_degraded_without_a_model(broken_client):
    body = broken_client.get("/api/health").json()
    assert body == {"status": "degraded", "model_loaded": False, "model_version": None}


def test_symptom_list(client):
    symptoms = client.get("/api/symptoms").json()["symptoms"]
    assert "fever" in symptoms
    assert symptoms == sorted(symptoms)


def test_predict_with_a_list(client):
    response = client.post("/api/predict", json={"symptoms": ["fever", "cough", "body aches"]})
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) >= 3
    assert body["predictions"][0]["condition"] == "Influenza"
    assert all(0 <= p["confidence"] <= 1 for p in body["predictions"])
    assert body["symptoms"] == ["fever", "cough", "body aches"]
    assert "not medical advice" in body["disclaimer"].lower()


def test_predict_with_a_comma_separated_string(client):
    response = client.post("/api/predict", json={"symptoms": "sneezing, itchy eyes"})
    assert response.status_code == 200
    assert response.json()["predictions"][0]["condition"] == "Allergic Rhinitis"


def test_predict_reports_ignored_symptoms(client):
    body = client.post("/api/predict", json={"symptoms": ["fever", "zzz"]}).json()
    assert body["ignored_symptoms"] == ["zzz"]


def test_empty_symptoms_return_the_required_message(client):
    for payload in ([], [""], "", "  ,  "):
        response = client.post("/api/predict", json={"symptoms": payload})
        assert response.status_code == 422
        assert response.json() == {"detail": EMPTY_MESSAGE}


def test_unknown_symptoms_return_the_unable_message(client):
    response = client.post("/api/predict", json={"symptoms": ["zzz"]})
    assert response.status_code == 422
    assert response.json() == {"detail": UNABLE_MESSAGE}


def test_missing_model_returns_503(broken_client):
    response = broken_client.post("/api/predict", json={"symptoms": ["fever"]})
    assert response.status_code == 503
    assert response.json() == {"detail": UNABLE_MESSAGE}


def test_malformed_body_is_rejected(client):
    assert client.post("/api/predict", json={"wrong": "field"}).status_code == 422
    assert client.post("/api/predict", json={"symptoms": [1, 2]}).status_code == 422


def test_unexpected_exception_returns_generic_500(client):
    def explode(_):
        raise RuntimeError("secret")

    client.app.state.service.check = explode
    response = client.post("/api/predict", json={"symptoms": ["fever"]})
    assert response.status_code == 500
    assert response.json() == {"detail": UNABLE_MESSAGE}


def test_openapi_docs_are_available(client):
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200
