import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATABASE_DIR / "calls.db"


class DatabaseManager:
    """SQLite storage for calls and conversation history."""

    def __init__(self, database_path=None):
        self.database_path = Path(database_path or DATABASE_PATH)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    def _connect(self):
        connection = sqlite3.connect(
            str(self.database_path),
            timeout=10,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def initialize_database(self):
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS calls (
                    call_id TEXT PRIMARY KEY,
                    caller_name TEXT,
                    requested_time TEXT,
                    callback_requested INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'active',
                    started_at TEXT NOT NULL,
                    ended_at TEXT
                )
            """)

            existing_cols = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(calls)").fetchall()
            }
            migrations = {
                "caller_phone": "ALTER TABLE calls ADD COLUMN caller_phone TEXT",
                "relationship": "ALTER TABLE calls ADD COLUMN relationship TEXT",
                "is_urgent": "ALTER TABLE calls ADD COLUMN is_urgent INTEGER DEFAULT 0",
                "summary": "ALTER TABLE calls ADD COLUMN summary TEXT",
            }
            for col, ddl in migrations.items():
                if col not in existing_cols:
                    connection.execute(ddl)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL,
                    turn_number INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (call_id)
                        REFERENCES calls(call_id)
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_turns_call_id
                ON conversation_turns(call_id)
            """)

        logger.info("Database initialized: %s", self.database_path)

    def start_call(self, call_id, caller_phone=None):
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO calls (call_id, caller_phone, status, started_at)
                VALUES (?, ?, 'active', ?)
                """,
                (call_id, caller_phone, now),
            )

    def add_turn(self, call_id, turn_number, role, message):
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO conversation_turns
                (call_id, turn_number, role, message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (call_id, turn_number, role, message, now),
            )

    def mark_urgent(self, call_id, relationship=None, caller_name=None):
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE calls
                SET is_urgent = 1,
                    relationship = COALESCE(?, relationship),
                    caller_name = COALESCE(?, caller_name)
                WHERE call_id = ?
                """,
                (relationship, caller_name, call_id),
            )

    def end_call(
        self,
        call_id,
        caller_name=None,
        requested_time=None,
        callback_requested=False,
        caller_phone=None,
        relationship=None,
        is_urgent=None,
        summary=None,
    ):
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE calls
                SET caller_name = COALESCE(?, caller_name),
                    requested_time = COALESCE(?, requested_time),
                    callback_requested = ?,
                    caller_phone = COALESCE(?, caller_phone),
                    relationship = COALESCE(?, relationship),
                    is_urgent = COALESCE(?, is_urgent),
                    summary = COALESCE(?, summary),
                    status = 'completed',
                    ended_at = ?
                WHERE call_id = ?
                """,
                (
                    caller_name,
                    requested_time,
                    int(callback_requested),
                    caller_phone,
                    relationship,
                    int(is_urgent) if is_urgent is not None else None,
                    summary,
                    now,
                    call_id,
                ),
            )

    def get_call(self, call_id):
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM calls WHERE call_id = ?",
                (call_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_call_history(self, limit=20):
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM calls
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (max(1, min(int(limit), 100)),),
            ).fetchall()

        return [dict(row) for row in rows]

    def get_conversation(self, call_id):
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, message, turn_number, created_at
                FROM conversation_turns
                WHERE call_id = ?
                ORDER BY id ASC
                """,
                (call_id,),
            ).fetchall()

        return [dict(row) for row in rows]
