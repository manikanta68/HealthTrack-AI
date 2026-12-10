import joblib
import pytest

from ml.predictor import (
    MIN_RESULTS,
    UNABLE_TO_PREDICT_MESSAGE,
    ModelLoadError,
    PredictionError,
    SymptomPredictor,
)


def test_returns_at_least_three_conditions_with_valid_scores(predictor):
    result = predictor.predict(["fever", "cough"])
    assert len(result.conditions) >= MIN_RESULTS
    scores = [item.confidence for item in result.conditions]
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert sum(scores) <= 1.0 + 1e-9


def test_conditions_are_sorted_by_confidence(predictor):
    scores = [c.confidence for c in predictor.predict(["headache"]).conditions]
    assert scores == sorted(scores, reverse=True)


def test_never_returns_more_than_top_k(trained):
    limited = SymptomPredictor.from_file(trained.model_path, top_k=3)
    assert len(limited.predict(["fatigue"]).conditions) == 3


@pytest.mark.parametrize(
    ("symptoms", "expected"),
    [
        (["wheezing", "shortness of breath", "chest tightness"], "Asthma"),
        (["painful urination", "frequent urination"], "Urinary Tract Infection"),
        (["sneezing", "itchy eyes", "watery eyes"], "Allergic Rhinitis"),
        (["sore throat", "swollen lymph nodes", "difficulty swallowing"], "Strep Throat"),
        (["headache", "sensitivity to light", "nausea"], "Migraine"),
        (["diarrhea", "vomiting", "stomach cramps"], {"Food Poisoning", "Gastroenteritis"}),
        (["pale skin", "weakness", "fatigue"], "Anemia"),
    ],
)
def test_top_prediction_for_classic_presentations(predictor, symptoms, expected):
    top = predictor.predict(symptoms).conditions[0].condition
    assert top in ({expected} if isinstance(expected, str) else expected)


def test_everyday_wording_and_typos_are_understood(predictor):
    plain = predictor.predict(["abdominal pain", "vomiting"])
    casual = predictor.predict(["tummy ache", "throwing up"])
    assert casual.recognized_symptoms == plain.recognized_symptoms
    assert casual.conditions == plain.conditions
    assert predictor.predict(["fevar"]).recognized_symptoms == ("fever",)


def test_vague_symptom_gives_spread_out_confidence_not_certainty(predictor):
    best = predictor.predict(["fever"]).conditions[0].confidence
    assert best < 0.6


def test_unknown_symptoms_are_reported_but_do_not_block_prediction(predictor):
    result = predictor.predict(["fever", "purple elephant"])
    assert result.recognized_symptoms == ("fever",)
    assert result.ignored_symptoms == ("purple elephant",)


@pytest.mark.parametrize("symptoms", [[], ["xyz"], ["asdfgh", "qwerty"]])
def test_no_recognised_symptoms_raises_prediction_error(predictor, symptoms):
    with pytest.raises(PredictionError) as excinfo:
        predictor.predict(symptoms)
    assert excinfo.value.message == UNABLE_TO_PREDICT_MESSAGE


def test_ignored_symptoms_are_attached_to_the_error(predictor):
    with pytest.raises(PredictionError) as excinfo:
        predictor.predict(["zzz"])
    assert excinfo.value.ignored_symptoms == ("zzz",)
    assert excinfo.value.hint


def test_low_confidence_raises_prediction_error(trained):
    strict = SymptomPredictor.from_file(trained.model_path, min_confidence=0.99)
    with pytest.raises(PredictionError, match="below"):
        strict.predict(["fever"])


def test_model_failure_is_wrapped_in_prediction_error(trained):
    class Exploding:
        named_steps = {"vectorizer": type("V", (), {"vocabulary_": {"fever": 0}})()}
        classes_ = ["Flu", "Cold", "Other"]

        def predict_proba(self, _):
            raise RuntimeError("boom")

    broken = SymptomPredictor(Exploding())
    with pytest.raises(PredictionError, match="error during prediction"):
        broken.predict(["fever"])


def test_to_dict_is_json_friendly(predictor):
    payload = predictor.predict(["cough"]).to_dict()
    assert set(payload) == {"symptoms", "ignored_symptoms", "predictions", "model_version"}
    assert all(set(item) == {"condition", "confidence"} for item in payload["predictions"])


def test_vocabulary_and_version_are_exposed(predictor):
    assert "fever" in predictor.symptom_vocabulary
    assert len(predictor.conditions) == 14
    assert "@" in predictor.model_version


def test_constructor_validates_arguments(trained):
    pipeline = joblib.load(trained.model_path)["pipeline"]
    with pytest.raises(ValueError, match="top_k"):
        SymptomPredictor(pipeline, top_k=2)
    with pytest.raises(ValueError, match="min_confidence"):
        SymptomPredictor(pipeline, min_confidence=1.5)


def test_loading_missing_file_raises_model_load_error(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        SymptomPredictor.from_file(tmp_path / "nope.joblib")


def test_loading_corrupt_file_raises_model_load_error(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"this is not a model")
    with pytest.raises(ModelLoadError, match="Could not read"):
        SymptomPredictor.from_file(bad)


def test_loading_wrong_format_raises_model_load_error(tmp_path):
    wrong = tmp_path / "wrong.joblib"
    joblib.dump({"something": "else"}, wrong)
    with pytest.raises(ModelLoadError, match="unexpected format"):
        SymptomPredictor.from_file(wrong)


def test_object_that_is_not_a_pipeline_is_rejected():
    with pytest.raises(ModelLoadError):
        SymptomPredictor(object())
