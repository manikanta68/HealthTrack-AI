"""Application settings, overridable with ``HEALTHTRACK_*`` environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ml.config import (
    DATA_DIR,
    DEFAULT_DATASET_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    model_path: Path = DEFAULT_MODEL_PATH
    dataset_path: Path = DEFAULT_DATASET_PATH
    metrics_path: Path = DEFAULT_METRICS_PATH
    db_path: Path = DATA_DIR / "healthtrack.db"

    top_k: int = 5  # most conditions shown on the results page
    min_confidence: float = 0.15  # below this the model "cannot predict"
    max_input_chars: int = 500
    max_symptoms: int = 15
    max_symptom_chars: int = 60

    # When the model file is missing or unreadable, train a fresh one at startup.
    train_if_missing: bool = True

    @classmethod
    def from_env(cls) -> Settings:
        defaults = cls()
        return cls(
            model_path=Path(os.environ.get("HEALTHTRACK_MODEL_PATH", defaults.model_path)),
            dataset_path=Path(os.environ.get("HEALTHTRACK_DATASET_PATH", defaults.dataset_path)),
            metrics_path=Path(os.environ.get("HEALTHTRACK_METRICS_PATH", defaults.metrics_path)),
            db_path=Path(os.environ.get("HEALTHTRACK_DB_PATH", defaults.db_path)),
            train_if_missing=_env_bool("HEALTHTRACK_TRAIN_IF_MISSING", defaults.train_if_missing),
        )
