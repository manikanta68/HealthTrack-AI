"""Load a trained model and turn symptom text into ranked condition suggestions."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.symptoms import SEPARATOR, resolve_symptoms

logger = logging.getLogger(__name__)

# Shown to users whenever the model cannot produce a usable prediction.
UNABLE_TO_PREDICT_MESSAGE = "Unable to predict conditions at this time"

MIN_RESULTS = 3  # the results page always lists at least this many conditions
DISPLAY_FLOOR = 0.01  # beyond MIN_RESULTS, hide conditions below 1% confidence


class ModelLoadError(RuntimeError):
    """The model file is missing, unreadable or not in the expected format."""


class PredictionError(Exception):
    """No usable prediction could be produced for the given symptoms.

    ``message`` is always the user-facing text. ``detail`` is for logs, and ``hint`` is an
    optional user-safe suggestion on how to get a better result.
    """

    message = UNABLE_TO_PREDICT_MESSAGE

    def __init__(
        self,
        detail: str = "",
        *,
        hint: str = "",
        ignored_symptoms: Sequence[str] = (),
    ) -> None:
        super().__init__(detail or self.message)
        self.detail = detail or self.message
        self.hint = hint
        self.ignored_symptoms = tuple(ignored_symptoms)


class ModelUnavailableError(PredictionError):
    """The service started without a working model."""


@dataclass(frozen=True)
class ConditionScore:
    condition: str
    confidence: float  # 0-1 probability estimated by the model


@dataclass(frozen=True)
class PredictionResult:
    conditions: tuple[ConditionScore, ...]
    recognized_symptoms: tuple[str, ...]
    ignored_symptoms: tuple[str, ...]
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "symptoms": list(self.recognized_symptoms),
            "ignored_symptoms": list(self.ignored_symptoms),
            "predictions": [
                {"condition": c.condition, "confidence": round(c.confidence, 4)}
                for c in self.conditions
            ],
            "model_version": self.model_version,
        }


class SymptomPredictor:
    """Wraps a fitted scikit-learn pipeline.

    Args:
        pipeline: fitted ``Pipeline`` with ``vectorizer`` and ``classifier`` steps.
        metadata: dictionary stored next to the pipeline at training time.
        top_k: maximum number of conditions to return.
        min_confidence: if even the best condition scores below this, the symptoms are
            considered too vague and a ``PredictionError`` is raised.
    """

    def __init__(
        self,
        pipeline: Any,
        metadata: dict[str, Any] | None = None,
        *,
        top_k: int = 5,
        min_confidence: float = 0.15,
    ) -> None:
        if top_k < MIN_RESULTS:
            raise ValueError(f"top_k must be at least {MIN_RESULTS}")
        if not 0.0 <= min_confidence < 1.0:
            raise ValueError("min_confidence must be in [0, 1)")
        try:
            vectorizer = pipeline.named_steps["vectorizer"]
            self._classes = [str(label) for label in pipeline.classes_]
            self._vocabulary = frozenset(vectorizer.vocabulary_)
            pipeline.predict_proba  # noqa: B018 - fail early if the model has no probabilities
        except (AttributeError, KeyError) as exc:
            raise ModelLoadError(f"Object is not a fitted symptom pipeline: {exc}") from exc

        self._pipeline = pipeline
        self._metadata = metadata or {}
        self._top_k = top_k
        self._min_confidence = min_confidence

    @classmethod
    def from_file(cls, path: Path | str, **kwargs: Any) -> SymptomPredictor:
        """Load a model saved by ``ml.train``.

        Only load files you trust: joblib uses pickle, which can execute code.
        """
        path = Path(path)
        if not path.is_file():
            raise ModelLoadError(f"Model file not found: {path}")
        try:
            bundle = joblib.load(path)
        except Exception as exc:
            raise ModelLoadError(f"Could not read model file {path}: {exc}") from exc
        if not isinstance(bundle, dict) or "pipeline" not in bundle:
            raise ModelLoadError(f"Model file {path} has an unexpected format")
        return cls(bundle["pipeline"], bundle.get("metadata"), **kwargs)

    @property
    def symptom_vocabulary(self) -> tuple[str, ...]:
        return tuple(sorted(self._vocabulary))

    @property
    def conditions(self) -> tuple[str, ...]:
        return tuple(self._classes)

    @property
    def model_version(self) -> str:
        name = self._metadata.get("name", "model")
        trained = str(self._metadata.get("trained_at", "unknown"))[:10]
        return f"{name}@{trained}"

    def predict(self, symptoms: Sequence[str]) -> PredictionResult:
        """Rank likely conditions for the given free-text symptoms.

        Raises:
            PredictionError: if no symptom is recognised, the model fails, or the best
                guess is below ``min_confidence``.
        """
        recognized, ignored = resolve_symptoms(symptoms, self._vocabulary)
        if not recognized:
            raise PredictionError(
                "No entered symptom matched the model vocabulary",
                hint="Try common terms such as fever, cough, headache or nausea.",
                ignored_symptoms=ignored,
            )

        try:
            probabilities = self._pipeline.predict_proba([SEPARATOR.join(recognized)])[0]
        except Exception as exc:
            logger.exception("predict_proba failed")
            raise PredictionError("Model raised an error during prediction") from exc
        if not np.all(np.isfinite(probabilities)):
            raise PredictionError("Model returned non-finite probabilities")

        order = np.argsort(-probabilities, kind="stable")
        if probabilities[order[0]] < self._min_confidence:
            raise PredictionError(
                f"Best confidence {probabilities[order[0]]:.3f} is below {self._min_confidence}",
                hint="These symptoms are too general to point to a condition. "
                "Try adding more symptoms.",
                ignored_symptoms=ignored,
            )

        chosen = [i for i in order[: self._top_k] if probabilities[i] >= DISPLAY_FLOOR]
        if len(chosen) < MIN_RESULTS:
            chosen = list(order[:MIN_RESULTS])

        return PredictionResult(
            conditions=tuple(
                ConditionScore(self._classes[i], float(probabilities[i])) for i in chosen
            ),
            recognized_symptoms=tuple(recognized),
            ignored_symptoms=tuple(ignored),
            model_version=self.model_version,
        )
