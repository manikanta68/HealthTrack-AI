"""End-to-end tests of the HTML pages through FastAPI's test client."""

import re
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app, load_predictor
from tests.conftest import EMPTY_MESSAGE, UNABLE_MESSAGE, csrf_token_from


# ------------------------------------------------------------------ requirement 1: form
def test_home_page_shows_the_symptom_form(client):
    response = client.get("/")
    assert response.status_code == 200
    assert 'name="symptoms"' in response.text
    assert 'action="/predict"' in response.text
    assert "Not medical advice" in response.text


@pytest.mark.parametrize("value", ["", "   ", ",", " , ;\n,"])
def test_submitting_without_symptoms_shows_the_required_error(client, value):
    response = client.post("/predict", data={"symptoms": value})
    assert response.status_code == 422
    assert EMPTY_MESSAGE in response.text
    assert 'role="alert"' in response.text


def test_submitting_with_the_field_missing_shows_the_required_error(client):
    response = client.post("/predict", data={})
    assert EMPTY_MESSAGE in response.text


def test_form_has_no_browser_validation_so_the_server_message_is_shown(client):
    form = re.search(r"<form[^>]*action=\"/predict\"[^>]*>", client.get("/").text).group(0)
    assert "novalidate" in form
    assert "required" not in client.get("/").text.split("<textarea")[1].split(">")[0]


# ------------------------------------------------------ requirements 2 and 3: predictions
def test_valid_symptoms_show_at_least_three_conditions_with_confidence(client):
    response = client.post("/predict", data={"symptoms": "fever, cough, body aches"})
    assert response.status_code == 200
    names = re.findall(r'class="result-name">([^<]+)<', response.text)
    scores = [float(s) for s in re.findall(r'class="result-score">([\d.]+)%<', response.text)]
    assert len(names) >= 3
    assert len(names) == len(scores)
    assert all(0 <= score <= 100 for score in scores)
    assert scores == sorted(scores, reverse=True)
    assert names[0] == "Influenza"


def test_results_page_offers_to_save(client):
    html = client.post("/predict", data={"symptoms": "headache"}).text
    assert 'action="/save"' in html
    assert "Save these results" in html


def test_input_is_understood_in_everyday_words(client):
    html = client.post("/predict", data={"symptoms": "Tummy ache; Throwing up"}).text
    assert "abdominal pain" in html
    assert "vomiting" in html


def test_unrecognised_symptoms_are_listed_but_do_not_block_results(client):
    html = client.post("/predict", data={"symptoms": "fever, purple elephant"}).text
    assert "We did not recognise: purple elephant" in html
    assert 'class="result-name"' in html


# ------------------------------------------------------------ requirement 4: error handling
def test_only_unknown_symptoms_show_the_unable_message(client):
    response = client.post("/predict", data={"symptoms": "zzzz, qqqq"})
    assert response.status_code == 422
    assert UNABLE_MESSAGE in response.text
    assert "We did not recognise: zzzz, qqqq" in response.text
    assert "Traceback" not in response.text


def test_missing_model_shows_the_unable_message(broken_client):
    response = broken_client.post("/predict", data={"symptoms": "fever"})
    assert response.status_code == 503
    assert UNABLE_MESSAGE in response.text


def test_home_page_still_loads_without_a_model(broken_client):
    assert broken_client.get("/").status_code == 200


def test_unexpected_exception_is_hidden_from_the_user(client):
    def explode(_):
        raise RuntimeError("secret internal detail")

    client.app.state.service.check = explode
    response = client.post("/predict", data={"symptoms": "fever"})
    assert response.status_code == 500
    assert UNABLE_MESSAGE in response.text
    assert "secret internal detail" not in response.text


# ------------------------------------------------------------------------ input limits
def test_overlong_input_is_rejected(client):
    response = client.post("/predict", data={"symptoms": "fever, " * 200})
    assert response.status_code == 422
    assert "under 500 characters" in response.text


def test_too_many_symptoms_are_rejected(client):
    many = ", ".join(f"s{i}" for i in range(16))
    response = client.post("/predict", data={"symptoms": many})
    assert response.status_code == 422
    assert "no more than 15" in response.text


def test_entered_text_is_kept_in_the_box_after_an_error(client):
    response = client.post("/predict", data={"symptoms": "zzzz"})
    assert ">zzzz</textarea>" in response.text


def test_html_in_input_is_escaped(client):
    payload = "<script>alert(1)</script>"
    html = client.post("/predict", data={"symptoms": payload}).text
    assert payload not in html
    assert "&lt;script&gt;" in html
    html = client.post("/predict", data={"symptoms": f"fever, {payload}"}).text
    assert payload not in html


# --------------------------------------------------------------------------- saving
def _predict_and_get_token(client, symptoms="fever, cough"):
    html = client.post("/predict", data={"symptoms": symptoms}).text
    return csrf_token_from(html)


def test_saving_stores_the_result_and_shows_it(client):
    token = _predict_and_get_token(client, "fever, sore throat")
    response = client.post(
        "/save", data={"symptoms": "fever, sore throat", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/saved?saved=1"

    page = client.get(response.headers["location"])
    assert "Your results were saved" in page.text
    assert "Strep Throat" in page.text
    assert client.app.state.store.count() == 1


def test_saved_page_is_empty_at_first(client):
    response = client.get("/saved")
    assert response.status_code == 200
    assert "Nothing saved yet" in response.text


def test_saved_results_are_listed_newest_first(client):
    for symptoms in ("headache", "wheezing, shortness of breath"):
        token = _predict_and_get_token(client, symptoms)
        client.post("/save", data={"symptoms": symptoms, "csrf_token": token})
    html = client.get("/saved").text
    assert html.index("Result #2") < html.index("Result #1")
    assert "Asthma" in html


def test_saving_without_a_valid_csrf_token_is_forbidden(client):
    _predict_and_get_token(client)
    response = client.post("/save", data={"symptoms": "fever", "csrf_token": "wrong"})
    assert response.status_code == 403
    assert client.app.state.store.count() == 0


def test_saving_from_a_client_with_no_cookie_is_forbidden(client, settings):
    token = _predict_and_get_token(client)
    with TestClient(create_app(settings)) as stranger:
        response = stranger.post("/save", data={"symptoms": "fever", "csrf_token": token})
        assert response.status_code == 403


def test_save_recomputes_the_prediction_instead_of_trusting_the_client(client):
    token = _predict_and_get_token(client)
    response = client.post(
        "/save",
        data={"symptoms": "fever", "csrf_token": token,
              "conditions": "Fake Disease", "confidence": "100"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    stored = client.app.state.store.get(1)
    assert "Fake Disease" not in {p["condition"] for p in stored.predictions}


def test_saving_empty_symptoms_is_rejected(client):
    token = _predict_and_get_token(client)
    response = client.post("/save", data={"symptoms": "", "csrf_token": token})
    assert response.status_code == 422
    assert EMPTY_MESSAGE in response.text


def test_save_failure_is_reported_without_a_crash(client, settings):
    token = _predict_and_get_token(client)

    def broken_save(_):
        raise sqlite3.OperationalError("disk full")

    client.app.state.store.save = broken_save
    response = client.post("/save", data={"symptoms": "fever", "csrf_token": token})
    assert response.status_code == 500
    assert "could not save your results" in response.text.lower()
    assert "disk full" not in response.text


def test_saved_page_handles_an_unreadable_database(client):
    def broken_list(*_, **__):
        raise sqlite3.OperationalError("locked")

    client.app.state.store.list_recent = broken_list
    response = client.get("/saved")
    assert response.status_code == 500
    assert "unavailable" in response.text


def test_invalid_saved_query_parameter_is_rejected(client):
    assert client.get("/saved?saved=abc").status_code == 422


# ------------------------------------------------------------------------ security
def test_security_headers_are_present(client):
    headers = client.get("/").headers
    assert "default-src 'self'" in headers["content-security-policy"]
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"


def test_csrf_cookie_is_http_only_and_same_site(client):
    cookie = client.get("/").headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "samesite=lax" in cookie


def test_static_assets_are_served(client):
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


# ------------------------------------------------------------------ startup behaviour
def test_missing_model_is_trained_automatically_when_allowed(tmp_path, dataset_path):
    settings = Settings(
        model_path=tmp_path / "auto.joblib",
        dataset_path=dataset_path,
        metrics_path=tmp_path / "auto.json",
        db_path=tmp_path / "auto.db",
        train_if_missing=True,
    )
    predictor = load_predictor(settings)
    assert predictor is not None
    assert settings.model_path.is_file()


def test_corrupt_model_is_retrained_when_allowed(tmp_path, dataset_path):
    model_path = tmp_path / "corrupt.joblib"
    model_path.write_bytes(b"garbage")
    settings = Settings(
        model_path=model_path,
        dataset_path=dataset_path,
        metrics_path=tmp_path / "m.json",
        db_path=tmp_path / "x.db",
        train_if_missing=True,
    )
    assert load_predictor(settings) is not None


def test_no_predictor_when_model_and_dataset_are_both_missing(tmp_path):
    settings = Settings(
        model_path=tmp_path / "none.joblib",
        dataset_path=tmp_path / "none.csv",
        metrics_path=tmp_path / "none.json",
        db_path=tmp_path / "none.db",
        train_if_missing=True,
    )
    assert load_predictor(settings) is None
