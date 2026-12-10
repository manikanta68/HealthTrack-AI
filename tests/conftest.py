"""Shared fixtures.

The model is trained once per test session into a temporary directory, so the tests
never depend on (or modify) the files in ``models/`` and ``data/``.
"""

import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from ml.generate_dataset import write_dataset
from ml.predictor import SymptomPredictor
from ml.train import train

EMPTY_MESSAGE = "Please enter at least one symptom"
UNABLE_MESSAGE = "Unable to predict conditions at this time"


@pytest.fixture(scope="session")
def dataset_path(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("data") / "dataset.csv")


@pytest.fixture(scope="session")
def trained(tmp_path_factory, dataset_path):
    folder = tmp_path_factory.mktemp("model")
    model_path = folder / "model.joblib"
    metrics_path = folder / "metrics.json"
    metrics = train(dataset_path, model_path, metrics_path)
    return SimpleNamespace(model_path=model_path, metrics_path=metrics_path, metrics=metrics)


@pytest.fixture(scope="session")
def predictor(trained):
    return SymptomPredictor.from_file(trained.model_path)


@pytest.fixture
def settings(tmp_path, trained, dataset_path):
    return Settings(
        model_path=trained.model_path,
        dataset_path=dataset_path,
        metrics_path=trained.metrics_path,
        db_path=tmp_path / "test.db",
        train_if_missing=False,
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def broken_client(settings, tmp_path):
    """An app whose model file does not exist, so no predictor is available."""
    broken = Settings(
        model_path=tmp_path / "missing.joblib",
        dataset_path=settings.dataset_path,
        metrics_path=tmp_path / "metrics.json",
        db_path=tmp_path / "broken.db",
        train_if_missing=False,
    )
    with TestClient(create_app(broken)) as test_client:
        yield test_client


def csrf_token_from(html: str) -> str:
    match = re.search(r'name="csrf_token" value="([^"]+)"', html)
    assert match, "results page has no CSRF token"
    return match.group(1)
