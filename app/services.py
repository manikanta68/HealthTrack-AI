"""Application service: validate input, then ask the model for a prediction."""

from __future__ import annotations

from collections.abc import Sequence

from app.config import Settings
from app.validation import parse_symptom_input
from ml.predictor import ModelUnavailableError, PredictionResult, SymptomPredictor


class SymptomCheckService:
    """Single entry point used by both the HTML pages and the JSON API.

    Keeping validation and prediction behind one method means the two front ends cannot
    drift apart, and the logic is easy to unit test without HTTP.
    """

    def __init__(self, predictor: SymptomPredictor | None, settings: Settings) -> None:
        self._predictor = predictor
        self._settings = settings

    @property
    def model_loaded(self) -> bool:
        return self._predictor is not None

    @property
    def model_version(self) -> str | None:
        return self._predictor.model_version if self._predictor else None

    @property
    def vocabulary(self) -> tuple[str, ...]:
        return self._predictor.symptom_vocabulary if self._predictor else ()

    def check(self, raw_symptoms: str | Sequence[str] | None) -> PredictionResult:
        """Validate ``raw_symptoms`` and predict.

        Raises:
            SymptomInputError: input is empty or too large.
            ModelUnavailableError: no model could be loaded at startup.
            PredictionError: the model could not produce a prediction.
        """
        symptoms = parse_symptom_input(
            raw_symptoms,
            max_chars=self._settings.max_input_chars,
            max_symptoms=self._settings.max_symptoms,
            max_symptom_chars=self._settings.max_symptom_chars,
        )
        if self._predictor is None:
            raise ModelUnavailableError("No model is loaded")
        return self._predictor.predict(symptoms)
