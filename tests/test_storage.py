import sqlite3

import pytest

from app.storage import ResultStore
from ml.predictor import ConditionScore, PredictionResult


def make_result(symptoms=("fever",), version="test@2026-01-01"):
    return PredictionResult(
        conditions=(ConditionScore("Influenza", 0.6), ConditionScore("Cold", 0.3),
                    ConditionScore("COVID-19", 0.1)),
        recognized_symptoms=tuple(symptoms),
        ignored_symptoms=(),
        model_version=version,
    )


@pytest.fixture
def store(tmp_path):
    result_store = ResultStore(tmp_path / "nested" / "results.db")
    result_store.init()
    return result_store


def test_save_then_get_round_trips(store):
    saved_id = store.save(make_result(["fever", "cough"]))
    saved = store.get(saved_id)
    assert saved is not None
    assert saved.symptoms == ["fever", "cough"]
    assert saved.predictions[0] == {"condition": "Influenza", "confidence": 0.6}
    assert saved.model_version == "test@2026-01-01"
    assert saved.created_at.endswith("+00:00")


def test_list_recent_returns_newest_first_and_respects_limit(store):
    ids = [store.save(make_result()) for _ in range(4)]
    assert [item.id for item in store.list_recent()] == ids[::-1]
    assert len(store.list_recent(limit=2)) == 2
    assert store.count() == 4


def test_get_unknown_id_returns_none(store):
    assert store.get(999) is None


def test_init_is_idempotent(store):
    store.save(make_result())
    store.init()
    assert store.count() == 1


def test_sql_injection_text_is_stored_literally(store):
    nasty = "x'); DROP TABLE saved_results; --"
    saved_id = store.save(make_result([nasty]))
    assert store.get(saved_id).symptoms == [nasty]
    assert store.count() == 1


def test_operations_fail_cleanly_when_the_database_is_unusable(tmp_path):
    unusable = ResultStore(tmp_path)  # a directory, not a file
    with pytest.raises(sqlite3.Error):
        unusable.save(make_result())
