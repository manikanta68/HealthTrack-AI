import json
import random

import joblib
import pytest

from ml.generate_dataset import CONDITION_PROFILES, write_dataset
from ml.symptoms import SEPARATOR
from ml.train import augment, load_dataset, thin_report, train


def test_training_writes_model_and_metrics(trained):
    assert trained.model_path.is_file()
    saved = json.loads(trained.metrics_path.read_text(encoding="utf-8"))
    assert saved["selected_model"] in saved["cross_validation"]
    assert saved["dataset"]["conditions"] == len(CONDITION_PROFILES)


def test_model_bundle_contains_pipeline_and_metadata(trained):
    bundle = joblib.load(trained.model_path)
    assert {"pipeline", "metadata"} <= set(bundle)
    assert {"name", "trained_at", "sklearn_version"} <= set(bundle["metadata"])


def test_held_out_accuracy_is_reasonable(trained):
    full = trained.metrics["test_complete_reports"]
    partial = trained.metrics["test_partial_reports"]
    assert full["accuracy"] > 0.85
    assert full["top_3_accuracy"] > 0.95
    assert partial["top_3_accuracy"] > 0.85


def test_confusion_matrix_covers_the_whole_test_set(trained):
    matrix = trained.metrics["confusion_matrix"]["matrix"]
    assert sum(sum(row) for row in matrix) == trained.metrics["dataset"]["test_rows"]


def test_training_is_reproducible(dataset_path, tmp_path):
    first = train(dataset_path, tmp_path / "a.joblib", tmp_path / "a.json", seed=7)
    second = train(dataset_path, tmp_path / "b.joblib", tmp_path / "b.json", seed=7)
    assert first == second


def test_thin_report_keeps_at_least_one_symptom_and_only_known_ones():
    rng = random.Random(0)
    original = "a|b|c|d"
    for _ in range(200):
        thinned = thin_report(original, rng, keep=0.1).split(SEPARATOR)
        assert thinned
        assert set(thinned) <= {"a", "b", "c", "d"}


def test_augment_adds_the_requested_copies():
    texts, labels = augment(["a|b", "c"], ["x", "y"], random.Random(0), copies=2)
    assert len(texts) == len(labels) == 6
    assert labels[:2] == ["x", "y"]


def test_load_dataset_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="generate_dataset"):
        load_dataset(tmp_path / "nope.csv")


def test_load_dataset_rejects_wrong_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required column"):
        load_dataset(path)


def test_load_dataset_rejects_rare_conditions(tmp_path):
    path = tmp_path / "small.csv"
    path.write_text("symptoms,condition\nfever,Flu\ncough,Flu\n", encoding="utf-8")
    with pytest.raises(ValueError, match="too few"):
        load_dataset(path)


def test_load_dataset_skips_blank_symptom_rows(tmp_path):
    source = write_dataset(tmp_path / "ok.csv", samples_per_condition=12)
    with source.open("a", encoding="utf-8") as handle:
        handle.write(" ,Asthma\n")
    texts, labels = load_dataset(source)
    assert all(text.strip() for text in texts)
    assert len(texts) == len(labels) == 12 * len(CONDITION_PROFILES)
