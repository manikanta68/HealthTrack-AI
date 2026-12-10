# HealthTrack AI

A symptom checker web app. A patient types their symptoms, and a machine-learning model suggests possible conditions, each with a confidence score. Built with **FastAPI**, **scikit-learn** and **SQLite**.

> **Not medical advice.** The model is trained on a small *synthetic* dataset invented for this project. It cannot diagnose anything and must not be used to make health decisions.

## Contents

- [Requirements coverage](#requirements-coverage)
- [Quick start](#quick-start)
- [How to use the app](#how-to-use-the-app)
- [Example input and output](#example-input-and-output)
- [Project structure](#project-structure)
- [The model](#the-model)
- [Error handling](#error-handling)
- [Testing](#testing)
- [Security notes](#security-notes)
- [Key decisions and trade-offs](#key-decisions-and-trade-offs)
- [Limitations and next steps](#limitations-and-next-steps)
- [AI usage](#ai-usage)

## Requirements coverage

| Priority | Requirement | Where it lives |
|---|---|---|
| Must | Symptom form; submitting nothing shows `Please enter at least one symptom` | `app/templates/index.html`, `app/validation.py` |
| Must | ML model on a mock dataset returns conditions with confidence scores | `ml/generate_dataset.py`, `ml/train.py`, `ml/predictor.py` |
| Should | Results page with at least three conditions, scores, and a save option | `app/templates/results.html`, `POST /save`, `app/storage.py` |
| Should | When no prediction is possible show `Unable to predict conditions at this time` | `ml/predictor.py`, `app/routes.py` |
| Could | README with run steps, model overview, example input/output | this file |

## Quick start

Requires **Python 3.10 or newer**.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
                                   # Windows cmd:        .venv\Scripts\activate.bat

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) regenerate the dataset and train the model
python -m ml.generate_dataset
python -m ml.train

# 4. Start the app
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>.

Step 3 is optional: if `models/model.joblib` is missing (or was saved by an incompatible scikit-learn version), the app trains a fresh model from `data/symptom_dataset.csv` on startup. Training takes a few seconds.

Interactive API docs are at <http://127.0.0.1:8000/docs>.

### Configuration (optional)

| Environment variable | Default | Purpose |
|---|---|---|
| `HEALTHTRACK_MODEL_PATH` | `models/model.joblib` | Where the trained model is read from |
| `HEALTHTRACK_DATASET_PATH` | `data/symptom_dataset.csv` | Training data |
| `HEALTHTRACK_DB_PATH` | `data/healthtrack.db` | SQLite file for saved results |
| `HEALTHTRACK_TRAIN_IF_MISSING` | `true` | Train at startup if the model is missing or unreadable |

## How to use the app

1. Open the home page and type symptoms separated by commas, or click the symptom chips.
2. Press **Check symptoms**. Submitting an empty form shows `Please enter at least one symptom`.
3. The results page lists the most likely conditions with confidence bars. Everyday wording and small typos are understood ("tummy ache" becomes *abdominal pain*, "fevar" becomes *fever*). Anything not recognised is listed and left out.
4. Press **Save these results** to store the result. **Saved results** in the menu lists everything saved so far.
5. If no prediction can be made (for example only unrecognised words are entered), the page shows `Unable to predict conditions at this time`.

## Example input and output

**Input** (form field or `POST /api/predict`):

```json
{ "symptoms": ["fever", "sore throat", "swollen glands"] }
```

**Output:**

```json
{
  "symptoms": ["fever", "sore throat", "swollen lymph nodes"],
  "ignored_symptoms": [],
  "predictions": [
    { "condition": "Strep Throat", "confidence": 0.9948 },
    { "condition": "Bronchitis", "confidence": 0.0023 },
    { "condition": "Influenza", "confidence": 0.0015 }
  ],
  "model_version": "logistic_regression@2026-12-10",
  "disclaimer": "HealthTrack AI is a demonstration built on ..."
}
```

Note that "swollen glands" was mapped to the canonical symptom *swollen lymph nodes*.

A vague input produces a spread-out answer instead of false certainty. `["fever"]` returns roughly: Strep Throat 25%, Sinusitis 12%, Bronchitis 10%, Food Poisoning 9%, Gastroenteritis 9%.

`curl` example:

```bash
curl -s -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"symptoms": ["fever", "cough", "body aches"]}'
```

Error responses:

| Case | HTTP status | Message |
|---|---|---|
| No symptoms entered | 422 | `Please enter at least one symptom` |
| Nothing recognised, or too vague | 422 | `Unable to predict conditions at this time` |
| Model could not be loaded | 503 | `Unable to predict conditions at this time` |

## Project structure

```
healthtrack-ai/
├── app/                      # Web layer (FastAPI)
│   ├── main.py               # App factory, startup (model loading), security headers
│   ├── routes.py             # HTML pages and JSON API
│   ├── services.py           # SymptomCheckService: validate input, then predict
│   ├── validation.py         # Parsing and limits for user input
│   ├── storage.py            # SQLite repository for saved results
│   ├── config.py             # Settings, overridable with environment variables
│   ├── templates/            # Jinja2 templates (autoescaped)
│   └── static/               # CSS and a little progressive-enhancement JS
├── ml/                       # ML layer (no dependency on the web app)
│   ├── generate_dataset.py   # Builds the synthetic dataset from condition profiles
│   ├── train.py              # Training, model selection and evaluation
│   ├── predictor.py          # Loads the model and returns ranked conditions
│   └── symptoms.py           # Text normalisation, synonyms, typo matching
├── data/symptom_dataset.csv  # Mock dataset (3,080 rows)
├── models/metrics.json       # Evaluation results from the last training run
├── tests/                    # pytest suite (146 tests)
└── .github/workflows/ci.yml  # Lint and tests on every push
```

How a request flows:

```
Browser --POST /predict--> routes.py --> SymptomCheckService
                                            |-- validation.py   (empty? too long?)
                                            '-- SymptomPredictor (ml/predictor.py)
                                                  |-- symptoms.py  (normalise, synonyms, typos)
                                                  '-- scikit-learn pipeline -> probabilities
```

The ML layer knows nothing about HTTP, and the routes know nothing about scikit-learn. Both the HTML form and the JSON API go through the same `SymptomCheckService`, so they behave identically.

## The model

### Data

There is no real clinical data here. `ml/generate_dataset.py` defines a *profile* for each of 14 conditions (for example Influenza: fever 85%, body aches 85%, fatigue 85%, cough 75%, ...). It samples 220 patients per condition from those probabilities and adds an unrelated symptom to 20% of them as noise. The result is 3,080 rows over 14 conditions and 38 symptoms, saved to `data/symptom_dataset.csv`. A fixed seed makes it reproducible. The profiles are illustrative and are not medical knowledge.

Conditions overlap on purpose (fever appears in influenza, COVID-19 and strep throat), so the model has to give real probabilities rather than certainties.

### Features

Each row becomes a binary vector with one column per symptom (1 if mentioned). This is scikit-learn's `CountVectorizer(binary=True)` with a custom analyzer that splits on `|`.

### Training and model selection (`python -m ml.train`)

1. Hold out 20% of rows as a stratified **test set** that is never used for any decision.
2. **Augment the training rows.** Each row gets three randomly thinned copies (each symptom kept with probability 0.6). People type the symptoms they notice, not a complete clinical picture. A model trained only on full symptom sets would treat every symptom the user *didn't* type as evidence it is absent, and become wildly overconfident. Early experiments with `BernoulliNB` showed exactly this (100% confidence from two symptoms; a single "fever" ranking a urinary tract infection first), which is why it is not a candidate.
3. Compare **Multinomial Naive Bayes** and **Logistic Regression** with 5-fold cross-validation on the training split, scored on partial reports. The winner is the one with the lowest **log loss**, because the app shows probabilities as confidence scores and log loss measures probability quality, not just whether the top guess was right.
4. Evaluate the winner once on the test set and write the results to `models/metrics.json`.

### Results

Selected model: **Logistic Regression**.

| Held-out test set (616 rows) | Complete reports | Partial reports |
|---|---|---|
| Accuracy | 0.935 | 0.770 |
| Top-3 accuracy | 0.995 | 0.959 |
| Macro F1 | 0.935 | 0.768 |
| Log loss | 0.159 | 0.554 |

*Complete* means the full symptom list from the dataset. *Partial* means each symptom was dropped with probability 0.4, which simulates someone reporting only some of what they feel. Top-3 accuracy matters most for this app, since it always shows several conditions.

Cross-validation (partial reports): Logistic Regression log loss 0.579 and accuracy 0.784; Multinomial Naive Bayes log loss 0.585 and accuracy 0.783. They are close, and Logistic Regression won narrowly.

Per-class precision, recall and the confusion matrix are in `models/metrics.json`. The weakest pair is Gastroenteritis versus Food Poisoning, which share most of their symptoms in the profiles.

**How to read these numbers:** they measure how well the model learned the *mock* data. They say nothing about clinical accuracy. Rows with only one or two symptoms also appear many times, so some test rows have an identical twin in the training set, which makes the complete-report scores a little optimistic. The partial-report scores are the more honest figure.

### From scores to what the user sees

`SymptomPredictor.predict` in `ml/predictor.py`:

1. Normalises and matches each phrase to the model's vocabulary (exact, synonym, then typo-tolerant match). Unmatched phrases are returned as `ignored_symptoms`.
2. Raises `PredictionError` if nothing was recognised.
3. Calls `predict_proba` and sorts conditions from most to least likely.
4. Raises `PredictionError` if the best score is below 0.15, meaning the symptoms are too general to point anywhere.
5. Returns the top 5 conditions, hiding any below 1% but always keeping at least 3.

## Error handling

| Situation | Behaviour |
|---|---|
| Empty, blank or punctuation-only input | `Please enter at least one symptom` (HTTP 422); the form keeps what was typed |
| Input over 500 characters, 15 symptoms, or 60 characters per symptom | A specific validation message (422) |
| No symptom recognised, or best confidence below 0.15 | `Unable to predict conditions at this time` plus a hint listing unrecognised words (422) |
| Model file missing, unreadable or incompatible | Retrained at startup if allowed; otherwise the app still starts, and predictions show `Unable to predict conditions at this time` (503) |
| Model raises during prediction | Logged with a stack trace; the user sees the generic message, never internals (500) |
| Database error while saving or listing | Friendly message on the page, logged; the app keeps running (500) |

The browser form uses `novalidate`, so the server's message (the same one the API returns) is what the user sees instead of a browser tooltip.

## Testing

```bash
pip install -r requirements-dev.txt
pytest                                       # 146 tests, about 7 seconds
pytest --cov=app --cov=ml --cov-report=term-missing   # 94% line coverage
ruff check .                                 # lint
```

The suite trains a model once into a temporary folder, so it never touches `models/` or `data/`.

| File | What it checks |
|---|---|
| `test_symptoms.py` | Normalisation, synonyms, typo matching, and that every synonym points to a real symptom |
| `test_dataset.py` | Determinism, class balance, valid probabilities, CSV format |
| `test_train.py` | Metrics and model files, reproducibility, augmentation, dataset validation errors |
| `test_predictor.py` | At least 3 sorted results with scores in [0, 1], classic presentations rank correctly, vague input is not overconfident, error paths, corrupt model files |
| `test_validation.py` | Empty and blank input, separators, length limits |
| `test_storage.py` | Save and load, ordering, SQL-injection text stored literally, database failure |
| `test_service.py` | Validation order, missing model, settings from the environment |
| `test_web.py` | Each requirement through the real HTML pages, escaping of HTML, CSRF, security headers, save failures, startup retraining |
| `test_api.py` | JSON endpoints, error codes and messages, health check |

CI (`.github/workflows/ci.yml`) runs lint and tests on Python 3.10 and 3.12.

## Security notes

- **Server-side validation** for every input, with length and count limits.
- **Output escaping:** Jinja2 autoescape is on. A test posts `<script>` and checks it is escaped.
- **SQL:** every query is parameterised.
- **CSRF protection** on `POST /save` (double-submit token in an HttpOnly, SameSite=Lax cookie). `POST /predict` stores nothing, so it needs no token.
- **No trust in the client:** saving re-runs the prediction on the server rather than storing scores sent from the browser.
- **Security headers:** a strict Content-Security-Policy (no inline scripts or styles, which is why confidence bars use `<progress>`), `X-Content-Type-Options`, `X-Frame-Options: DENY` and `Referrer-Policy`.
- **No internals leaked:** exceptions are logged server-side and users see a generic message.
- **Model file:** loaded with joblib, which uses pickle. Only load model files you created yourself.
- **Privacy:** only symptoms and predictions are stored. No names or other personal data are collected.

## Key decisions and trade-offs

| Decision | Reason |
|---|---|
| Logistic Regression and Naive Bayes instead of a neural network | Small tabular data. They give real probabilities, train in seconds and can be explained in a minute. |
| Thinned-copy augmentation | Real users report a subset of their symptoms. It fixed overconfidence seen in early experiments. |
| Select on log loss | The app displays probabilities as "confidence", so their quality is what matters. |
| `ml/` independent of `app/` | The model can be trained and tested without a web server, and either side can be swapped. |
| Service layer shared by the HTML pages and the JSON API | One validation and prediction path, so they cannot disagree. |
| Server-rendered pages instead of a JavaScript framework | Simple, accessible, works without JavaScript, and nothing extra to build. |
| SQLite for saving | Zero setup and enough for a demo. Behind `ResultStore`, so it can be replaced. |
| Retrain on startup if the model is missing | The app works straight after cloning, even if scikit-learn versions differ. |
| Model binary is git-ignored, `metrics.json` is committed | Binaries are unreviewable and version-sensitive. Metrics are deterministic for a given seed. |
| `422` for bad input, `503` for no model | Meaningful HTTP semantics, while the visible message stays exactly as specified. |

## Limitations and next steps

- The data is synthetic. A real version needs clinically validated data and review by medical professionals.
- No red-flag handling for emergencies (chest pain, difficulty breathing). A real product must advise urgent care.
- Symptoms are a fixed vocabulary of 38 terms. Unknown phrases are ignored rather than learned.
- No user accounts: saved results are shared by everyone who uses the instance.
- Next steps: rate limiting, symptom severity and duration, probability calibration checks, and a model registry instead of a local file.

## AI usage

This project was written with AI assistance, as the assignment allows.

**Tool:** Claude (Anthropic), used in a chat session.

**What it touched:**

- First draft of essentially all of the code, tests and this README: project structure, the dataset generator and condition profiles, the training and evaluation script, the predictor, the FastAPI app, templates and CSS, the pytest suite and the CI workflow.
- The design choices in [Key decisions](#key-decisions-and-trade-offs).

**What was verified in the session** (by running the code, not just reading it):

- `ruff check .` passes and all 146 tests pass (94% line coverage).
- The app was exercised end to end with FastAPI's test client: empty submission, valid prediction, saving, unknown symptoms, the JSON API.
- Early model behaviour was inspected by hand. The first version used Bernoulli Naive Bayes and gave implausible output (100% from two symptoms; "fever" ranking a urinary tract infection first). That led to the partial-report augmentation and the change of candidate models.
- The typo threshold was lowered from 0.85 to 0.80 after "fevar" failed to match "fever".

**What I reviewed and changed myself:**

- _To be filled in by the author before submitting: list the parts of the code you read and understood, anything you changed, and anything you ran yourself._
