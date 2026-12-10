"""Symptom text normalisation and vocabulary matching.

Everything that turns free text typed by a patient into the canonical symptom
names the model was trained on lives here, so the web layer never needs to know
how matching works.

Matching order for each phrase:
1. exact match after normalisation ("Sore  Throat!" -> "sore throat")
2. synonym table ("tummy ache" -> "abdominal pain")
3. fuzzy match against vocabulary and synonyms, to forgive typos ("fevar" -> "fever")
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Collection, Iterable

# Symptoms are joined with this character when handed to the vectoriser.
SEPARATOR = "|"

# Minimum difflib similarity ratio (0-1) for a typo to be accepted.
FUZZY_CUTOFF = 0.80

# Everyday phrases -> canonical symptom names used in the dataset.
SYNONYMS: dict[str, str] = {
    "temperature": "fever",
    "high temperature": "fever",
    "feverish": "fever",
    "running a fever": "fever",
    "coughing": "cough",
    "dry cough": "cough",
    "wet cough": "cough",
    "throat pain": "sore throat",
    "scratchy throat": "sore throat",
    "painful throat": "sore throat",
    "stuffy nose": "nasal congestion",
    "blocked nose": "nasal congestion",
    "congestion": "nasal congestion",
    "congested": "nasal congestion",
    "sniffles": "runny nose",
    "sneeze": "sneezing",
    "achy": "body aches",
    "aches": "body aches",
    "body pain": "body aches",
    "muscle pain": "body aches",
    "muscle aches": "body aches",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "exhaustion": "fatigue",
    "exhausted": "fatigue",
    "lethargy": "fatigue",
    "shivering": "chills",
    "breathlessness": "shortness of breath",
    "short of breath": "shortness of breath",
    "difficulty breathing": "shortness of breath",
    "trouble breathing": "shortness of breath",
    "cant smell": "loss of smell",
    "no sense of smell": "loss of smell",
    "anosmia": "loss of smell",
    "cant taste": "loss of taste",
    "no sense of taste": "loss of taste",
    "teary eyes": "watery eyes",
    "sinus pain": "facial pain",
    "sinus pressure": "facial pain",
    "nauseous": "nausea",
    "nauseated": "nausea",
    "queasy": "nausea",
    "feeling sick": "nausea",
    "throwing up": "vomiting",
    "puking": "vomiting",
    "loose stools": "diarrhea",
    "diarrhoea": "diarrhea",
    "stomach ache": "abdominal pain",
    "stomach pain": "abdominal pain",
    "tummy ache": "abdominal pain",
    "belly pain": "abdominal pain",
    "cramps": "stomach cramps",
    "lightheaded": "dizziness",
    "dizzy": "dizziness",
    "light sensitive": "sensitivity to light",
    "photophobia": "sensitivity to light",
    "noise sensitivity": "sensitivity to sound",
    "sound sensitive": "sensitivity to sound",
    "wheeze": "wheezing",
    "tight chest": "chest tightness",
    "burning urination": "painful urination",
    "burning when peeing": "painful urination",
    "frequent peeing": "frequent urination",
    "peeing a lot": "frequent urination",
    "pale": "pale skin",
    "weak": "weakness",
    "painful swallowing": "difficulty swallowing",
    "pain when swallowing": "difficulty swallowing",
    "swollen glands": "swollen lymph nodes",
    "post nasal drip": "postnasal drip",
    "phlegm": "mucus production",
    "mucus": "mucus production",
    "no appetite": "loss of appetite",
    "not hungry": "loss of appetite",
    "fast heartbeat": "rapid heartbeat",
    "palpitations": "rapid heartbeat",
    "tight muscles": "muscle tension",
}

_NON_ALNUM = re.compile(r"[^a-z0-9\s]")
_WHITESPACE = re.compile(r"\s+")


def split_symptoms(document: str) -> list[str]:
    """Analyzer for ``CountVectorizer``: split ``"a|b|c"`` into ``["a", "b", "c"]``.

    Defined at module level (not as a lambda) so the fitted pipeline can be pickled.
    """
    return [token for token in document.split(SEPARATOR) if token]


def normalize_symptom(text: str) -> str:
    """Lower-case, strip punctuation and collapse whitespace."""
    cleaned = text.lower().replace("-", " ").replace("_", " ")
    cleaned = _NON_ALNUM.sub("", cleaned)
    return _WHITESPACE.sub(" ", cleaned).strip()


def resolve_symptom(
    text: str, vocabulary: Collection[str], *, cutoff: float = FUZZY_CUTOFF
) -> str | None:
    """Map one free-text phrase to a canonical symptom, or ``None`` if unknown."""
    normalized = normalize_symptom(text)
    if not normalized:
        return None
    if normalized in vocabulary:
        return normalized

    alias = SYNONYMS.get(normalized)
    if alias is not None:
        return alias if alias in vocabulary else None

    candidates = sorted(set(vocabulary) | set(SYNONYMS))
    matches = difflib.get_close_matches(normalized, candidates, n=1, cutoff=cutoff)
    if not matches:
        return None
    best = matches[0]
    if best in vocabulary:
        return best
    alias = SYNONYMS[best]
    return alias if alias in vocabulary else None


def resolve_symptoms(
    texts: Iterable[str], vocabulary: Collection[str]
) -> tuple[list[str], list[str]]:
    """Resolve many phrases.

    Returns ``(recognized, ignored)``. ``recognized`` is de-duplicated and keeps input
    order; ``ignored`` holds the original phrases that could not be matched.
    """
    recognized: list[str] = []
    ignored: list[str] = []
    for text in texts:
        canonical = resolve_symptom(text, vocabulary)
        if canonical is None:
            phrase = text.strip()
            if phrase and phrase not in ignored:
                ignored.append(phrase)
        elif canonical not in recognized:
            recognized.append(canonical)
    return recognized, ignored
