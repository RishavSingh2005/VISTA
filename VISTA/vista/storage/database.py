"""Lightweight SQLite persistence for scenes, tasks, and resumable evaluation runs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class VistaDatabase:
    """SQLite store supporting resumable evaluations and dashboard queries."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS evaluations (
                    model_name TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    condition TEXT NOT NULL,
                    category TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    ground_truth_json TEXT NOT NULL,
                    expected_answerable INTEGER NOT NULL,
                    raw_response TEXT,
                    parsed_response_json TEXT,
                    error_status TEXT,
                    correct INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    PRIMARY KEY (model_name, task_id, condition)
                );

                CREATE TABLE IF NOT EXISTS counterfactual_results (
                    model_name TEXT NOT NULL,
                    pair_id TEXT NOT NULL,
                    experiment_type TEXT NOT NULL,
                    transformation TEXT NOT NULL,
                    original_correct INTEGER NOT NULL,
                    modified_correct INTEGER NOT NULL,
                    original_answer TEXT NOT NULL,
                    modified_answer TEXT NOT NULL,
                    expected_answer_changed INTEGER NOT NULL,
                    model_answer_changed INTEGER NOT NULL,
                    PRIMARY KEY (model_name, pair_id)
                );
                """
            )

    def get_cached_evaluation(
        self, model_name: str, task_id: str, condition: str
    ) -> dict[str, Any] | None:
        """Return cached evaluation row if already completed without transient error."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM evaluations
                WHERE model_name = ? AND task_id = ? AND condition = ?
                  AND (error_status IS NULL OR error_status = 'invalid_json')
                """,
                (model_name, task_id, condition),
            ).fetchone()
            return dict(row) if row is not None else None

    def upsert_evaluation(self, record: dict[str, Any]) -> None:
        """Insert or update a single evaluation result."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluations (
                    model_name, task_id, condition, category, difficulty,
                    ground_truth_json, expected_answerable, raw_response,
                    parsed_response_json, error_status, correct, latency_ms, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_name, task_id, condition) DO UPDATE SET
                    raw_response=excluded.raw_response,
                    parsed_response_json=excluded.parsed_response_json,
                    error_status=excluded.error_status,
                    correct=excluded.correct,
                    latency_ms=excluded.latency_ms,
                    timestamp=excluded.timestamp
                """,
                (
                    record["model_name"],
                    record["task_id"],
                    record["condition"],
                    record["category"],
                    record["difficulty"],
                    json.dumps(record["ground_truth"]),
                    int(record["expected_answerable"]),
                    record.get("raw_response"),
                    json.dumps(record["parsed_response"]) if record.get("parsed_response") else None,
                    record.get("error_status"),
                    int(record["correct"]),
                    float(record["latency_ms"]),
                    record["timestamp"],
                ),
            )

    def upsert_counterfactual(self, record: dict[str, Any]) -> None:
        """Insert or update a paired counterfactual evaluation outcome."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO counterfactual_results (
                    model_name, pair_id, experiment_type, transformation,
                    original_correct, modified_correct, original_answer,
                    modified_answer, expected_answer_changed, model_answer_changed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_name, pair_id) DO UPDATE SET
                    original_correct=excluded.original_correct,
                    modified_correct=excluded.modified_correct,
                    original_answer=excluded.original_answer,
                    modified_answer=excluded.modified_answer,
                    model_answer_changed=excluded.model_answer_changed
                """,
                (
                    record["model_name"],
                    record["pair_id"],
                    record["experiment_type"],
                    record["transformation"],
                    int(record["original_correct"]),
                    int(record["modified_correct"]),
                    record["original_answer"],
                    record["modified_answer"],
                    int(record["expected_answer_changed"]),
                    int(record["model_answer_changed"]),
                ),
            )
