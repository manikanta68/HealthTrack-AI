"""SQLite persistence for saved prediction results."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ml.predictor import PredictionResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS saved_results (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    symptoms      TEXT NOT NULL,
    predictions   TEXT NOT NULL,
    model_version TEXT NOT NULL
)
"""


@dataclass(frozen=True)
class SavedResult:
    id: int
    created_at: str  # ISO 8601, UTC
    symptoms: list[str]
    predictions: list[dict]  # [{"condition": str, "confidence": float}, ...]
    model_version: str


class ResultStore:
    """Tiny repository around one SQLite file.

    A new connection is opened per operation, so the store is safe to use from FastAPI's
    worker threads. All SQL is parameterised.
    """

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    def init(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(_SCHEMA)

    def save(self, result: PredictionResult) -> int:
        """Store a prediction and return its new id."""
        payload = result.to_dict()
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO saved_results (created_at, symptoms, predictions, model_version) "
                "VALUES (?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    json.dumps(payload["symptoms"]),
                    json.dumps(payload["predictions"]),
                    payload["model_version"],
                ),
            )
            return int(cursor.lastrowid)

    def list_recent(self, limit: int = 50) -> list[SavedResult]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM saved_results ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [self._to_saved(row) for row in rows]

    def get(self, result_id: int) -> SavedResult | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM saved_results WHERE id = ?", (int(result_id),)
            ).fetchone()
        return self._to_saved(row) if row else None

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM saved_results").fetchone()[0])

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path, timeout=5)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _to_saved(row: sqlite3.Row) -> SavedResult:
        return SavedResult(
            id=row["id"],
            created_at=row["created_at"],
            symptoms=json.loads(row["symptoms"]),
            predictions=json.loads(row["predictions"]),
            model_version=row["model_version"],
        )
