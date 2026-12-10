import csv

import pytest

from ml.generate_dataset import CONDITION_PROFILES, SYMPTOMS, build_dataset, write_dataset
from ml.symptoms import SEPARATOR


def test_dataset_is_deterministic_for_a_seed():
    assert build_dataset(20, seed=1) == build_dataset(20, seed=1)


def test_different_seeds_give_different_data():
    assert build_dataset(20, seed=1) != build_dataset(20, seed=2)


def test_every_condition_has_the_requested_number_of_rows():
    rows = build_dataset(15, seed=3)
    for condition in CONDITION_PROFILES:
        assert sum(1 for _, label in rows if label == condition) == 15


def test_every_row_has_at_least_one_known_symptom():
    for symptoms, _ in build_dataset(30, seed=4):
        items = symptoms.split(SEPARATOR)
        assert items
        assert set(items) <= set(SYMPTOMS)


def test_probabilities_are_valid():
    for condition, profile in CONDITION_PROFILES.items():
        assert profile, condition
        assert all(0 < p <= 1 for p in profile.values()), condition


@pytest.mark.parametrize("kwargs", [{"samples_per_condition": 0}, {"noise_rate": 1.5}])
def test_build_dataset_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError, match="must"):
        build_dataset(**kwargs)


def test_write_dataset_creates_csv_with_expected_columns(tmp_path):
    path = write_dataset(tmp_path / "nested" / "data.csv", samples_per_condition=5)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert set(rows[0]) == {"symptoms", "condition"}
    assert len(rows) == 5 * len(CONDITION_PROFILES)
