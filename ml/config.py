"""Shared filesystem locations and constants for the ML layer."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

DEFAULT_DATASET_PATH = DATA_DIR / "symptom_dataset.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "model.joblib"
DEFAULT_METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_SEED = 42
