"""SQLite storage. Queries are parameterised, so complaint text cannot inject SQL."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from common import config
from task1_maintenance_agent.schemas import ComplaintResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS complaints (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint    TEXT NOT NULL,
    category     TEXT NOT NULL CHECK (category IN ('Electrical','Mechanical','Sensor','Unknown')),
    priority     TEXT NOT NULL CHECK (priority IN ('Low','Medium','High')),
    reason       TEXT NOT NULL,
    needs_review INTEGER NOT NULL DEFAULT 0,
    engine       TEXT NOT NULL,
    created_at   TEXT NOT NULL
)
"""


def _connect(db_path: Path | None) -> sqlite3.Connection:
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute(SCHEMA)
    return connection


def save(result: ComplaintResult, db_path: Path | None = None) -> ComplaintResult:
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect(db_path)) as connection, connection:  # commit, then close
        cursor = connection.execute(
            "INSERT INTO complaints (complaint, category, priority, reason, needs_review,"
            " engine, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (result.complaint, result.category.value, result.priority.value,
             result.reason, int(result.needs_review), result.engine, created_at),
        )
    return result.model_copy(update={"id": cursor.lastrowid, "created_at": created_at})


def history(limit: int = 100, db_path: Path | None = None) -> list[dict]:
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT * FROM complaints ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]
