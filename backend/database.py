from __future__ import annotations

import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "predictions.db"


def get_connection() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL,
                hours_studied REAL NOT NULL,
                attendance REAL NOT NULL,
                previous_score REAL NOT NULL,
                assignments_completed INTEGER NOT NULL,
                sleep_hours REAL NOT NULL,
                sample_question_papers_practiced INTEGER NOT NULL,
                extracurricular_activities INTEGER NOT NULL,
                predicted_score REAL NOT NULL,
                performance_label TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_prediction(record: dict) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO predictions (
                student_name,
                hours_studied,
                attendance,
                previous_score,
                assignments_completed,
                sleep_hours,
                sample_question_papers_practiced,
                extracurricular_activities,
                predicted_score,
                performance_label
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["student_name"],
                record["hours_studied"],
                record["attendance"],
                record["previous_score"],
                record["assignments_completed"],
                record["sleep_hours"],
                record["sample_question_papers_practiced"],
                record["extracurricular_activities"],
                record["predicted_score"],
                record["performance_label"],
            ),
        )


def fetch_recent_predictions(limit: int = 10) -> list[dict]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT student_name, predicted_score, performance_label, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]
