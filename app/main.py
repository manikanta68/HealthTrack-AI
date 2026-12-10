"""FastAPI application factory.

Run with ``uvicorn app.main:app --reload``.
"""

import logging
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.config import Settings
from app.routes import api, pages
from app.services import SymptomCheckService
from app.storage import ResultStore
from ml.predictor import ModelLoadError, SymptomPredictor
from ml.train import train

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
    "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)
# Swagger UI loads scripts from a CDN, so the strict policy is skipped for the API docs only.
_DOC_PATHS = ("/docs", "/redoc", "/openapi.json")


def load_predictor(settings: Settings) -> SymptomPredictor | None:
    """Load the model, training one first if allowed and needed.

    Returns ``None`` (instead of crashing the server) when no model can be loaded; every
    prediction request then shows "Unable to predict conditions at this time".
    """

    def load() -> SymptomPredictor:
        return SymptomPredictor.from_file(
            settings.model_path, top_k=settings.top_k, min_confidence=settings.min_confidence
        )

    def retrain() -> SymptomPredictor:
        train(settings.dataset_path, settings.model_path, settings.metrics_path)
        return load()

    try:
        if not settings.model_path.exists() and settings.train_if_missing:
            logger.warning("No model at %s; training one from %s", settings.model_path,
                           settings.dataset_path)
            return retrain()
        try:
            return load()
        except ModelLoadError:
            if not settings.train_if_missing:
                raise
            logger.warning("Model unreadable (version mismatch?); retraining")
            return retrain()
    except Exception:
        logger.exception("Predictor unavailable; the app will report an error on predictions")
        return None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    app.state.service = SymptomCheckService(load_predictor(settings), settings)

    store = ResultStore(settings.db_path)
    try:
        store.init()
    except (sqlite3.Error, OSError):
        logger.exception("Could not initialise the results database at %s", settings.db_path)
    app.state.store = store
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(
        title="HealthTrack AI",
        version=__version__,
        description="Symptom checker demo. Not medical advice.",
        lifespan=lifespan,
    )
    app.state.settings = settings or Settings.from_env()
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.include_router(pages)
    app.include_router(api)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        if not request.url.path.startswith(_DOC_PATHS):
            response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        return response

    return app


app = create_app()
