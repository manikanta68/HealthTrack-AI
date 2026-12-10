import pytest

from ml.generate_dataset import SYMPTOMS
from ml.symptoms import (
    SYNONYMS,
    normalize_symptom,
    resolve_symptom,
    resolve_symptoms,
    split_symptoms,
)

VOCAB = frozenset(SYMPTOMS)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Sore   Throat!! ", "sore throat"),
        ("FEVER", "fever"),
        ("body-aches", "body aches"),
        ("loss_of_smell", "loss of smell"),
        ("can't smell", "cant smell"),
        ("", ""),
        ("!!!", ""),
    ],
)
def test_normalize_symptom(raw, expected):
    assert normalize_symptom(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("fever", "fever"),
        ("Sore Throat", "sore throat"),
        ("tummy ache", "abdominal pain"),
        ("Throwing up", "vomiting"),
        ("can't smell", "loss of smell"),
        ("fevar", "fever"),  # typo
        ("headaches", "headache"),  # plural
        ("tird", "fatigue"),  # typo of a synonym
    ],
)
def test_resolve_symptom_known_inputs(raw, expected):
    assert resolve_symptom(raw, VOCAB) == expected


@pytest.mark.parametrize("raw", ["", "   ", "xyz", "spaceship", "purple elephant"])
def test_resolve_symptom_unknown_inputs(raw):
    assert resolve_symptom(raw, VOCAB) is None


def test_resolve_symptom_ignores_synonym_whose_target_is_not_in_vocabulary():
    assert resolve_symptom("tummy ache", frozenset({"fever"})) is None


def test_every_synonym_points_to_a_real_symptom():
    unknown = {target for target in SYNONYMS.values() if target not in VOCAB}
    assert not unknown, f"synonyms point to symptoms missing from the dataset: {unknown}"


def test_resolve_symptoms_deduplicates_and_reports_ignored():
    recognized, ignored = resolve_symptoms(
        ["Fever", "fever", "temperature", "zzz", "zzz", " "], VOCAB
    )
    assert recognized == ["fever"]
    assert ignored == ["zzz"]


def test_resolve_symptoms_keeps_input_order():
    recognized, _ = resolve_symptoms(["cough", "fever", "headache"], VOCAB)
    assert recognized == ["cough", "fever", "headache"]


def test_split_symptoms_analyzer():
    assert split_symptoms("fever|sore throat") == ["fever", "sore throat"]
    assert split_symptoms("") == []
