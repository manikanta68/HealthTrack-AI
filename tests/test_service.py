import pytest

from app.config import Settings
from app.services import SymptomCheckService
from app.validation import SymptomInputError
from ml.predictor import ModelUnavailableError, PredictionError


@pytest.fixture
def service(predictor):
    return SymptomCheckService(predictor, Settings())


def test_check_returns_a_prediction(service):
    result = service.check("fever, cough")
    assert len(result.conditions) >= 3


def test_check_validates_before_predicting(service):
    with pytest.raises(SymptomInputError):
        service.check("")


def test_check_without_a_model_raises_model_unavailable():
    unavailable = SymptomCheckService(None, Settings())
    assert not unavailable.model_loaded
    assert unavailable.model_version is None
    assert unavailable.vocabulary == ()
    with pytest.raises(ModelUnavailableError):
        unavailable.check("fever")


def test_empty_input_is_reported_before_a_missing_model():
    unavailable = SymptomCheckService(None, Settings())
    with pytest.raises(SymptomInputError):
        unavailable.check("")


def test_unknown_symptoms_raise_prediction_error(service):
    with pytest.raises(PredictionError):
        service.check("zzz")


def test_service_exposes_model_details(service):
    assert service.model_loaded
    assert service.model_version
    assert "fever" in service.vocabulary


def test_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HEALTHTRACK_DB_PATH", str(tmp_path / "custom.db"))
    monkeypatch.setenv("HEALTHTRACK_TRAIN_IF_MISSING", "false")
    settings = Settings.from_env()
    assert settings.db_path == tmp_path / "custom.db"
    assert settings.train_if_missing is False
