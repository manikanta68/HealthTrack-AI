"""HTTP routes: HTML pages (``pages``) and a small JSON API (``api``)."""

import logging
import re
import secrets
import sqlite3
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.services import SymptomCheckService
from app.storage import ResultStore
from app.validation import SymptomInputError
from ml.predictor import (
    UNABLE_TO_PREDICT_MESSAGE,
    ModelUnavailableError,
    PredictionError,
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
templates.env.filters["pct"] = lambda value: f"{value * 100:.1f}"

DISCLAIMER = (
    "HealthTrack AI is a demonstration built on a small synthetic dataset. It is not medical "
    "advice and cannot diagnose anything. If you are worried about your health, talk to a "
    "healthcare professional."
)

CSRF_COOKIE = "csrf_token"
_CSRF_FORMAT = re.compile(r"^[A-Za-z0-9_-]{20,128}$")

pages = APIRouter()
api = APIRouter(prefix="/api", tags=["api"])


# --------------------------------------------------------------------------- helpers
def get_service(request: Request) -> SymptomCheckService:
    return request.app.state.service


def get_store(request: Request) -> ResultStore:
    return request.app.state.store


ServiceDep = Annotated[SymptomCheckService, Depends(get_service)]
StoreDep = Annotated[ResultStore, Depends(get_store)]


def render(
    request: Request, template: str, context: dict | None = None, status_code: int = 200
) -> HTMLResponse:
    """Render a template and make sure the visitor has a CSRF cookie."""
    token = request.cookies.get(CSRF_COOKIE, "")
    is_new = not _CSRF_FORMAT.match(token)
    if is_new:
        token = secrets.token_urlsafe(32)

    page_context = {"csrf_token": token, "disclaimer": DISCLAIMER, **(context or {})}
    response = templates.TemplateResponse(
        request, template, page_context, status_code=status_code
    )
    if is_new:
        response.set_cookie(
            CSRF_COOKIE,
            token,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
        )
    return response


def _csrf_valid(request: Request, submitted: str) -> bool:
    cookie = request.cookies.get(CSRF_COOKIE, "")
    return bool(_CSRF_FORMAT.match(cookie)) and secrets.compare_digest(cookie, submitted)


def _form_page(
    request: Request,
    service: SymptomCheckService,
    *,
    symptoms_text: str = "",
    error: str | None = None,
    hint: str | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    return render(
        request,
        "index.html",
        {
            "symptoms_text": symptoms_text,
            "error": error,
            "hint": hint,
            "suggestions": service.vocabulary,
        },
        status_code,
    )


def _prediction_failure(
    request: Request, service: SymptomCheckService, symptoms_text: str, exc: PredictionError
) -> HTMLResponse:
    """Show the 'Unable to predict' message on the form page."""
    unavailable = isinstance(exc, ModelUnavailableError)
    logger.warning("Prediction failed: %s", exc.detail)
    hint = exc.hint
    if exc.ignored_symptoms:
        hint = f"We did not recognise: {', '.join(exc.ignored_symptoms)}. {hint}".strip()
    return _form_page(
        request,
        service,
        symptoms_text=symptoms_text,
        error=exc.message,
        hint=hint or None,
        status_code=503 if unavailable else 422,
    )


def _unexpected_failure(
    request: Request, service: SymptomCheckService, symptoms_text: str
) -> HTMLResponse:
    logger.exception("Unexpected error while predicting")
    return _form_page(
        request,
        service,
        symptoms_text=symptoms_text,
        error=UNABLE_TO_PREDICT_MESSAGE,
        status_code=500,
    )


# --------------------------------------------------------------------------- pages
@pages.get("/", response_class=HTMLResponse)
def index(request: Request, service: ServiceDep) -> HTMLResponse:
    return _form_page(request, service)


@pages.post("/predict", response_class=HTMLResponse)
def predict(
    request: Request, service: ServiceDep, symptoms: Annotated[str, Form()] = ""
) -> HTMLResponse:
    try:
        result = service.check(symptoms)
    except SymptomInputError as exc:
        return _form_page(request, service, symptoms_text=symptoms, error=exc.message,
                          status_code=422)
    except PredictionError as exc:
        return _prediction_failure(request, service, symptoms, exc)
    except Exception:
        return _unexpected_failure(request, service, symptoms)

    return render(request, "results.html", {"result": result, "save_error": None})


@pages.post("/save", response_model=None)
def save(
    request: Request,
    service: ServiceDep,
    store: StoreDep,
    symptoms: Annotated[str, Form()] = "",
    csrf_token: Annotated[str, Form()] = "",
) -> Response:
    """Save a result.

    The browser only sends back the symptoms; the server re-runs the (deterministic)
    prediction instead of trusting scores posted by the client.
    """
    if not _csrf_valid(request, csrf_token):
        return _form_page(
            request,
            service,
            symptoms_text=symptoms,
            error="Your session expired. Please check your symptoms again.",
            status_code=403,
        )
    try:
        result = service.check(symptoms)
    except SymptomInputError as exc:
        return _form_page(request, service, symptoms_text=symptoms, error=exc.message,
                          status_code=422)
    except PredictionError as exc:
        return _prediction_failure(request, service, symptoms, exc)
    except Exception:
        return _unexpected_failure(request, service, symptoms)

    try:
        saved_id = store.save(result)
    except (sqlite3.Error, OSError):
        logger.exception("Could not save result")
        return render(
            request,
            "results.html",
            {"result": result, "save_error": "We could not save your results. Please try again."},
            status_code=500,
        )
    return RedirectResponse(url=f"/saved?saved={saved_id}", status_code=303)


@pages.get("/saved", response_class=HTMLResponse)
def saved_results(
    request: Request,
    store: StoreDep,
    saved: Annotated[int | None, Query(ge=1)] = None,
) -> HTMLResponse:
    try:
        items = store.list_recent()
        load_error = None
    except (sqlite3.Error, OSError):
        logger.exception("Could not read saved results")
        items, load_error = [], "Saved results are unavailable right now."
    return render(
        request,
        "saved.html",
        {"items": items, "highlight_id": saved, "load_error": load_error},
        status_code=500 if load_error else 200,
    )


# --------------------------------------------------------------------------- JSON API
class PredictRequest(BaseModel):
    symptoms: list[str] | str = Field(
        description="Symptoms as a list, or one comma-separated string.",
        examples=[["fever", "cough", "body aches"]],
    )


class ConditionOut(BaseModel):
    condition: str
    confidence: float = Field(ge=0, le=1)


class PredictResponse(BaseModel):
    symptoms: list[str]
    ignored_symptoms: list[str]
    predictions: list[ConditionOut]
    model_version: str
    disclaimer: str = DISCLAIMER


@api.post("/predict", response_model=PredictResponse)
def api_predict(body: PredictRequest, service: ServiceDep) -> dict:
    try:
        result = service.check(body.symptoms)
    except SymptomInputError as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc
    except ModelUnavailableError as exc:
        logger.warning("Prediction failed: %s", exc.detail)
        raise HTTPException(status_code=503, detail=exc.message) from exc
    except PredictionError as exc:
        logger.warning("Prediction failed: %s", exc.detail)
        raise HTTPException(status_code=422, detail=exc.message) from exc
    except Exception as exc:
        logger.exception("Unexpected error while predicting")
        raise HTTPException(status_code=500, detail=UNABLE_TO_PREDICT_MESSAGE) from exc
    return result.to_dict()


@api.get("/symptoms")
def api_symptoms(service: ServiceDep) -> dict:
    return {"symptoms": list(service.vocabulary)}


@api.get("/health")
def api_health(service: ServiceDep) -> dict:
    return {
        "status": "ok" if service.model_loaded else "degraded",
        "model_loaded": service.model_loaded,
        "model_version": service.model_version,
    }
