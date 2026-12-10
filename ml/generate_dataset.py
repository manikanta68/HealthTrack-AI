"""Generate the mock symptom -> condition dataset.

The data is synthetic. Each condition has a profile that says how likely every
symptom is to appear for a patient with that condition. Samples are drawn from
those profiles with a little random noise, so conditions overlap the way real
ones do (fever appears in flu, COVID-19, strep throat, ...) and the model has to
output genuine probabilities rather than certainties.

The profiles are illustrative only and are NOT medical knowledge.

Run with ``python -m ml.generate_dataset``. Output is deterministic for a given seed.
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
from pathlib import Path

from ml.config import DEFAULT_DATASET_PATH, RANDOM_SEED
from ml.symptoms import SEPARATOR

logger = logging.getLogger(__name__)

# condition -> {symptom: probability the symptom is present}
CONDITION_PROFILES: dict[str, dict[str, float]] = {
    "Common Cold": {
        "runny nose": 0.85, "sneezing": 0.75, "nasal congestion": 0.80, "sore throat": 0.60,
        "cough": 0.55, "mucus production": 0.35, "postnasal drip": 0.30, "fatigue": 0.30,
        "headache": 0.25, "body aches": 0.20, "fever": 0.10,
    },
    "Influenza": {
        "fever": 0.85, "body aches": 0.85, "fatigue": 0.85, "cough": 0.75, "chills": 0.65,
        "headache": 0.60, "weakness": 0.50, "loss of appetite": 0.45, "sore throat": 0.40,
        "runny nose": 0.25, "nasal congestion": 0.25, "nausea": 0.15,
    },
    "COVID-19": {
        "cough": 0.75, "fatigue": 0.75, "fever": 0.65, "loss of smell": 0.60,
        "loss of taste": 0.55, "body aches": 0.50, "headache": 0.50, "shortness of breath": 0.40,
        "sore throat": 0.40, "nasal congestion": 0.35, "chills": 0.35, "diarrhea": 0.15,
        "chest tightness": 0.15,
    },
    "Allergic Rhinitis": {
        "sneezing": 0.90, "itchy eyes": 0.80, "runny nose": 0.80, "watery eyes": 0.75,
        "nasal congestion": 0.65, "postnasal drip": 0.35, "fatigue": 0.20, "cough": 0.20,
        "headache": 0.15,
    },
    "Sinusitis": {
        "facial pain": 0.85, "nasal congestion": 0.85, "headache": 0.60, "postnasal drip": 0.55,
        "mucus production": 0.50, "runny nose": 0.40, "cough": 0.35, "fever": 0.30,
        "loss of smell": 0.30, "fatigue": 0.30, "sore throat": 0.20,
    },
    "Strep Throat": {
        "sore throat": 0.95, "difficulty swallowing": 0.75, "fever": 0.70,
        "swollen lymph nodes": 0.65, "headache": 0.40, "fatigue": 0.35, "body aches": 0.30,
        "loss of appetite": 0.30, "nausea": 0.20, "cough": 0.05,
    },
    "Bronchitis": {
        "cough": 0.95, "mucus production": 0.75, "fatigue": 0.50, "chest tightness": 0.45,
        "shortness of breath": 0.35, "wheezing": 0.30, "sore throat": 0.30, "fever": 0.25,
        "body aches": 0.25, "chills": 0.20,
    },
    "Asthma": {
        "wheezing": 0.90, "shortness of breath": 0.90, "chest tightness": 0.80, "cough": 0.60,
        "fatigue": 0.25,
    },
    "Migraine": {
        "headache": 0.95, "sensitivity to light": 0.80, "sensitivity to sound": 0.70,
        "nausea": 0.65, "dizziness": 0.35, "vomiting": 0.30, "fatigue": 0.20,
    },
    "Tension Headache": {
        "headache": 0.95, "muscle tension": 0.70, "fatigue": 0.30, "sensitivity to sound": 0.15,
        "sensitivity to light": 0.10, "dizziness": 0.10,
    },
    "Gastroenteritis": {
        "diarrhea": 0.90, "nausea": 0.75, "stomach cramps": 0.70, "vomiting": 0.65,
        "abdominal pain": 0.60, "loss of appetite": 0.50, "fever": 0.45, "weakness": 0.40,
        "fatigue": 0.30, "headache": 0.20, "body aches": 0.20, "chills": 0.20,
    },
    "Food Poisoning": {
        "nausea": 0.85, "vomiting": 0.85, "diarrhea": 0.80, "stomach cramps": 0.75,
        "abdominal pain": 0.60, "weakness": 0.35, "fever": 0.30, "chills": 0.15, "headache": 0.15,
    },
    "Urinary Tract Infection": {
        "painful urination": 0.90, "frequent urination": 0.85, "cloudy urine": 0.50,
        "abdominal pain": 0.40, "fever": 0.20, "fatigue": 0.20, "nausea": 0.15, "chills": 0.15,
    },
    "Anemia": {
        "fatigue": 0.90, "weakness": 0.80, "pale skin": 0.70, "dizziness": 0.55,
        "rapid heartbeat": 0.40, "shortness of breath": 0.40, "headache": 0.35,
    },
}

# Every symptom that appears in at least one profile.
SYMPTOMS: tuple[str, ...] = tuple(
    sorted({symptom for profile in CONDITION_PROFILES.values() for symptom in profile})
)

DEFAULT_SAMPLES_PER_CONDITION = 220
DEFAULT_NOISE_RATE = 0.20


def build_dataset(
    samples_per_condition: int = DEFAULT_SAMPLES_PER_CONDITION,
    seed: int = RANDOM_SEED,
    noise_rate: float = DEFAULT_NOISE_RATE,
) -> list[tuple[str, str]]:
    """Return ``(symptoms_joined_by_separator, condition)`` rows.

    ``noise_rate`` is the chance that one unrelated symptom is added to a sample, which
    mimics unrelated complaints and keeps the model from being overconfident.
    """
    if samples_per_condition < 1:
        raise ValueError("samples_per_condition must be at least 1")
    if not 0.0 <= noise_rate <= 1.0:
        raise ValueError("noise_rate must be between 0 and 1")

    rng = random.Random(seed)
    rows: list[tuple[str, str]] = []
    for condition, profile in CONDITION_PROFILES.items():
        for _ in range(samples_per_condition):
            present: list[str] = []
            while not present:  # every patient reports at least one symptom
                present = [name for name, chance in profile.items() if rng.random() < chance]
                if rng.random() < noise_rate:
                    extras = [name for name in SYMPTOMS if name not in present]
                    present.append(rng.choice(extras))
            rows.append((SEPARATOR.join(sorted(present)), condition))
    rng.shuffle(rows)
    return rows


def write_dataset(
    path: Path = DEFAULT_DATASET_PATH,
    samples_per_condition: int = DEFAULT_SAMPLES_PER_CONDITION,
    seed: int = RANDOM_SEED,
    noise_rate: float = DEFAULT_NOISE_RATE,
) -> Path:
    """Write the dataset as CSV with columns ``symptoms,condition``."""
    rows = build_dataset(samples_per_condition, seed, noise_rate)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["symptoms", "condition"])
        writer.writerows(rows)
    logger.info("Wrote %d rows to %s", len(rows), path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES_PER_CONDITION,
                        help="samples per condition")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    path = write_dataset(args.output, args.samples, args.seed)
    print(f"Dataset written to {path}")


if __name__ == "__main__":
    main()
