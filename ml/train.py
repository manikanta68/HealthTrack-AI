"""Train, evaluate and persist the symptom -> condition model.

Run with ``python -m ml.train``.

Method
------
1. Load the CSV and hold out 20% of rows as a stratified test set.
2. Turn each row into a binary "symptom present" vector (``CountVectorizer``).
3. Augment the training split with randomly thinned copies of every row. Patients type
   only the symptoms they notice, not a full clinical picture, so the model must cope
   with partial reports. Without this, a model fitted on complete symptom sets would
   treat every symptom the user did not type as evidence it is absent and become
   overconfident (for example 100% for just two symptoms).
4. Compare two simple, explainable classifiers with 5-fold cross-validation on the
   training split only, scored on partial reports, and keep the one with the lowest log
   loss. Log loss is used instead of accuracy because the app displays probabilities as
   confidence scores, so probability quality matters.
   ``BernoulliNB`` is deliberately not a candidate: it counts absent symptoms as
   evidence, which is wrong for free-text input.
5. Evaluate the chosen model once on the untouched test split, both on complete rows and
   on thinned "partial report" rows, and write the numbers to ``models/metrics.json``.
6. Save the pipeline (vectoriser + classifier) with a little metadata via joblib.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ml.config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    RANDOM_SEED,
)
from ml.symptoms import SEPARATOR, split_symptoms

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"symptoms", "condition"}
MIN_SAMPLES_PER_CONDITION = 10
TEST_SIZE = 0.20
CV_FOLDS = 5
TOP_K = 3
AUGMENT_COPIES = 3  # thinned copies added per training row
KEEP_PROBABILITY = 0.60  # chance each symptom survives thinning


def load_dataset(path: Path) -> tuple[list[str], list[str]]:
    """Read and validate the training CSV. Returns ``(symptom_strings, conditions)``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Create it with `python -m ml.generate_dataset`."
        )
    frame = pd.read_csv(path, dtype=str).dropna()
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required column(s): {sorted(missing)}")

    frame = frame[frame["symptoms"].str.strip() != ""]
    counts = frame["condition"].value_counts()
    if counts.empty:
        raise ValueError("Dataset has no usable rows")
    if counts.min() < MIN_SAMPLES_PER_CONDITION:
        rare = counts[counts < MIN_SAMPLES_PER_CONDITION].index.tolist()
        raise ValueError(
            f"Every condition needs at least {MIN_SAMPLES_PER_CONDITION} rows; too few for: {rare}"
        )
    return frame["symptoms"].tolist(), frame["condition"].tolist()


def thin_report(text: str, rng: random.Random, keep: float = KEEP_PROBABILITY) -> str:
    """Randomly drop symptoms from one row (always keeping at least one)."""
    items = text.split(SEPARATOR)
    kept = [item for item in items if rng.random() < keep]
    return SEPARATOR.join(kept or [rng.choice(items)])


def augment(
    texts: list[str], labels: list[str], rng: random.Random, copies: int = AUGMENT_COPIES
) -> tuple[list[str], list[str]]:
    """Return the originals plus ``copies`` thinned versions of every row."""
    out_texts, out_labels = list(texts), list(labels)
    for _ in range(copies):
        out_texts.extend(thin_report(text, rng) for text in texts)
        out_labels.extend(labels)
    return out_texts, out_labels


def build_pipeline(classifier: Any) -> Pipeline:
    """Vectoriser (binary symptom flags) followed by a classifier."""
    return Pipeline(
        [
            ("vectorizer", CountVectorizer(analyzer=split_symptoms, binary=True)),
            ("classifier", classifier),
        ]
    )


def candidate_classifiers() -> dict[str, Any]:
    """The models compared during training."""
    return {
        "multinomial_naive_bayes": MultinomialNB(alpha=1.0),
        "logistic_regression": LogisticRegression(max_iter=1000),
    }


def _round(value: float) -> float:
    return round(float(value), 4)


def _cross_validate(
    name: str, x: list[str], y: list[str], seed: int
) -> dict[str, float]:
    """5-fold CV where each fold is trained on augmented rows and scored on partial reports."""
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    accuracies: list[float] = []
    losses: list[float] = []
    for fold, (train_idx, val_idx) in enumerate(folds.split(x, y)):
        rng = random.Random(seed + fold)
        x_train, y_train = augment([x[i] for i in train_idx], [y[i] for i in train_idx], rng)
        x_val = [thin_report(x[i], rng) for i in val_idx]
        y_val = [y[i] for i in val_idx]

        model = build_pipeline(candidate_classifiers()[name]).fit(x_train, y_train)
        probabilities = model.predict_proba(x_val)
        predictions = model.classes_[probabilities.argmax(axis=1)]
        accuracies.append(accuracy_score(y_val, predictions))
        losses.append(log_loss(y_val, probabilities, labels=model.classes_))

    mean_acc = sum(accuracies) / len(accuracies)
    std_acc = (sum((a - mean_acc) ** 2 for a in accuracies) / len(accuracies)) ** 0.5
    return {
        "partial_accuracy_mean": _round(mean_acc),
        "partial_accuracy_std": _round(std_acc),
        "partial_log_loss_mean": _round(sum(losses) / len(losses)),
    }


def _score(model: Pipeline, x: list[str], y: list[str]) -> dict[str, float]:
    classes = model.classes_
    probabilities = model.predict_proba(x)
    predictions = classes[probabilities.argmax(axis=1)]
    return {
        "accuracy": _round(accuracy_score(y, predictions)),
        f"top_{TOP_K}_accuracy": _round(
            top_k_accuracy_score(y, probabilities, k=TOP_K, labels=classes)
        ),
        "macro_f1": _round(f1_score(y, predictions, average="macro")),
        "log_loss": _round(log_loss(y, probabilities, labels=classes)),
    }


def train(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train, evaluate and save the model. Returns the metrics dictionary."""
    texts, labels = load_dataset(dataset_path)
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=TEST_SIZE, stratify=labels, random_state=seed
    )

    # --- model selection: cross-validation on the training split only ---------------
    cv_results: dict[str, dict[str, float]] = {}
    for name in candidate_classifiers():
        cv_results[name] = _cross_validate(name, x_train, y_train, seed)
        logger.info("CV %-24s %s", name, cv_results[name])
    best_name = min(cv_results, key=lambda name: cv_results[name]["partial_log_loss_mean"])

    # --- fit the winner on the augmented training split -----------------------------
    rng = random.Random(seed)
    x_fit, y_fit = augment(x_train, y_train, rng)
    model = build_pipeline(candidate_classifiers()[best_name]).fit(x_fit, y_fit)

    # --- final evaluation on the held-out test split --------------------------------
    classes = model.classes_
    x_test_partial = [thin_report(text, rng) for text in x_test]
    predictions = model.predict(x_test)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, predictions, labels=classes)

    metrics: dict[str, Any] = {
        "selected_model": best_name,
        "dataset": {
            "rows": len(texts),
            "conditions": len(classes),
            "symptoms": len(model.named_steps["vectorizer"].vocabulary_),
            "train_rows": len(x_train),
            "augmented_train_rows": len(x_fit),
            "test_rows": len(x_test),
        },
        "settings": {
            "seed": seed,
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "augment_copies": AUGMENT_COPIES,
            "keep_probability": KEEP_PROBABILITY,
        },
        "cross_validation": cv_results,
        "test_complete_reports": _score(model, x_test, y_test),
        "test_partial_reports": _score(model, x_test_partial, y_test),
        "per_class": {
            label: {
                "precision": _round(report[label]["precision"]),
                "recall": _round(report[label]["recall"]),
                "f1": _round(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in classes
        },
        "confusion_matrix": {"labels": list(classes), "matrix": matrix.tolist()},
    }

    # --- persist --------------------------------------------------------------------
    bundle = {
        "pipeline": model,
        "metadata": {
            "name": best_name,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sklearn_version": sklearn.__version__,
            "test_accuracy": metrics["test_complete_reports"]["accuracy"],
        },
    }
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)

    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved model to %s and metrics to %s", model_path, metrics_path)
    return metrics


def format_summary(metrics: dict[str, Any]) -> str:
    """Human-readable summary for the command line."""
    data = metrics["dataset"]
    full = metrics["test_complete_reports"]
    part = metrics["test_partial_reports"]
    top = f"top_{TOP_K}_accuracy"
    return "\n".join(
        [
            f"Selected model : {metrics['selected_model']}",
            f"Dataset        : {data['rows']} rows, {data['conditions']} conditions, "
            f"{data['symptoms']} symptoms",
            "",
            "Held-out test set        complete   partial",
            f"  accuracy               {full['accuracy']:.3f}      {part['accuracy']:.3f}",
            f"  top-{TOP_K} accuracy         {full[top]:.3f}      {part[top]:.3f}",
            f"  macro F1               {full['macro_f1']:.3f}      {part['macro_f1']:.3f}",
            f"  log loss               {full['log_loss']:.3f}      {part['log_loss']:.3f}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the HealthTrack AI symptom model.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    metrics = train(args.dataset, args.model, args.metrics, args.seed)
    print()
    print(format_summary(metrics))


if __name__ == "__main__":
    main()
