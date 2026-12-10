"""Server-side validation and parsing of symptom input."""

from __future__ import annotations

import re
from collections.abc import Sequence

EMPTY_SYMPTOMS_MESSAGE = "Please enter at least one symptom"

_SEPARATORS = re.compile(r"[,;\n\r]+")


class SymptomInputError(ValueError):
    """The user's input is not acceptable; ``message`` is safe to show to them."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def parse_symptom_input(
    raw: str | Sequence[str] | None,
    *,
    max_chars: int,
    max_symptoms: int,
    max_symptom_chars: int = 60,
) -> list[str]:
    """Split raw input into a clean list of symptom phrases.

    Accepts the form's comma/semicolon/newline separated string or a list of strings
    (JSON API). Raises ``SymptomInputError`` when the input is empty, too long, or has
    too many entries.
    """
    if raw is None:
        pieces: list[str] = []
    elif isinstance(raw, str):
        _check_length(len(raw), max_chars)
        pieces = _SEPARATORS.split(raw)
    else:
        if not all(isinstance(item, str) for item in raw):
            raise SymptomInputError("Symptoms must be text")
        _check_length(sum(len(item) for item in raw), max_chars)
        pieces = [part for item in raw for part in _SEPARATORS.split(item)]

    symptoms = [piece.strip() for piece in pieces if piece.strip()]
    if not symptoms:
        raise SymptomInputError(EMPTY_SYMPTOMS_MESSAGE)
    if len(symptoms) > max_symptoms:
        raise SymptomInputError(f"Please enter no more than {max_symptoms} symptoms")
    if any(len(symptom) > max_symptom_chars for symptom in symptoms):
        raise SymptomInputError(
            f"Each symptom must be at most {max_symptom_chars} characters long"
        )
    return symptoms


def _check_length(length: int, max_chars: int) -> None:
    if length > max_chars:
        raise SymptomInputError(f"Please keep your symptoms under {max_chars} characters")
