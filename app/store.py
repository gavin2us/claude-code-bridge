from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UNSET = object()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteStore:
    def __init__(self, db_path: Path):
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    latest_claude_session_id TEXT,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS message_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS permission_requests (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    suggestions_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    decision_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_message_events_session_id
                    ON message_events(session_id, created_at);

                CREATE INDEX IF NOT EXISTS idx_permission_requests_session_status
                    ON permission_requests(session_id, status, created_at);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_session(
        self,
        session_id: str,
        config: dict[str, Any],
        status: str = "created",
        latest_claude_session_id: str | None = None,
        last_error: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (
                    id, status, config_json, latest_claude_session_id, last_error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    status,
                    json.dumps(config),
                    latest_claude_session_id,
                    last_error,
                    now,
                    now,
                ),
            )
            self._conn.commit()
        row = self.get_session(session_id)
        if row is None:
            raise RuntimeError(f"failed to create session: {session_id}")
        return row

    def update_session(
        self,
        session_id: str,
        *,
        status: str | object = UNSET,
        config: dict[str, Any] | object = UNSET,
        latest_claude_session_id: str | None | object = UNSET,
        last_error: str | None | object = UNSET,
    ) -> dict[str, Any] | None:
        fields: list[str] = []
        values: list[Any] = []

        if status is not UNSET:
            fields.append("status = ?")
            values.append(status)
        if config is not UNSET:
            fields.append("config_json = ?")
            values.append(json.dumps(config))
        if latest_claude_session_id is not UNSET:
            fields.append("latest_claude_session_id = ?")
            values.append(latest_claude_session_id)
        if last_error is not UNSET:
            fields.append("last_error = ?")
            values.append(last_error)

        fields.append("updated_at = ?")
        values.append(utc_now_iso())
        values.append(session_id)

        with self._lock:
            self._conn.execute(
                f"UPDATE sessions SET {', '.join(fields)} WHERE id = ?",
                values,
            )
            self._conn.commit()
        return self.get_session(session_id)

    def hard_delete_session(self, session_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._conn.commit()

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return self._session_row_to_dict(row)

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY created_at ASC"
            ).fetchall()
        return [self._session_row_to_dict(row) for row in rows]

    def append_event(
        self,
        session_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO message_events (
                    session_id, event_type, payload_json, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (session_id, event_type, json.dumps(payload), utc_now_iso()),
            )
            self._conn.commit()

    def list_events(
        self,
        session_id: str,
        *,
        event_types: list[str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT id, session_id, event_type, payload_json, created_at
            FROM message_events
            WHERE session_id = ?
        """
        values: list[Any] = [session_id]
        if event_types:
            placeholders = ", ".join("?" for _ in event_types)
            query += f" AND event_type IN ({placeholders})"
            values.extend(event_types)

        query += " ORDER BY created_at ASC"
        if limit is not None:
            query += " LIMIT ?"
            values.append(limit)

        with self._lock:
            rows = self._conn.execute(query, values).fetchall()
        return [self._event_row_to_dict(row) for row in rows]

    def create_permission(
        self,
        permission_id: str,
        session_id: str,
        tool_name: str,
        input_payload: dict[str, Any],
        suggestions: list[Any],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO permission_requests (
                    id, session_id, tool_name, input_json, suggestions_json,
                    status, decision_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    permission_id,
                    session_id,
                    tool_name,
                    json.dumps(input_payload),
                    json.dumps(suggestions),
                    "pending",
                    None,
                    now,
                    now,
                ),
            )
            self._conn.commit()
        row = self.get_permission(permission_id)
        if row is None:
            raise RuntimeError(f"failed to create permission request: {permission_id}")
        return row

    def update_permission(
        self,
        permission_id: str,
        *,
        status: str | object = UNSET,
        decision: dict[str, Any] | None | object = UNSET,
    ) -> dict[str, Any] | None:
        fields: list[str] = []
        values: list[Any] = []

        if status is not UNSET:
            fields.append("status = ?")
            values.append(status)
        if decision is not UNSET:
            fields.append("decision_json = ?")
            values.append(json.dumps(decision) if decision is not None else None)

        fields.append("updated_at = ?")
        values.append(utc_now_iso())
        values.append(permission_id)

        with self._lock:
            self._conn.execute(
                f"UPDATE permission_requests SET {', '.join(fields)} WHERE id = ?",
                values,
            )
            self._conn.commit()
        return self.get_permission(permission_id)

    def get_permission(self, permission_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM permission_requests WHERE id = ?",
                (permission_id,),
            ).fetchone()
        if row is None:
            return None
        return self._permission_row_to_dict(row)

    def list_permissions(
        self,
        session_id: str,
        *,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if status is None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM permission_requests
                    WHERE session_id = ?
                    ORDER BY created_at ASC
                    """,
                    (session_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM permission_requests
                    WHERE session_id = ? AND status = ?
                    ORDER BY created_at ASC
                    """,
                    (session_id, status),
                ).fetchall()
        return [self._permission_row_to_dict(row) for row in rows]

    @staticmethod
    def _session_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "status": row["status"],
            "config": json.loads(row["config_json"]),
            "latest_claude_session_id": row["latest_claude_session_id"],
            "last_error": row["last_error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _permission_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        decision_json = row["decision_json"]
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "tool_name": row["tool_name"],
            "input": json.loads(row["input_json"]),
            "suggestions": json.loads(row["suggestions_json"]),
            "status": row["status"],
            "decision": json.loads(decision_json) if decision_json else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _event_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "event_type": row["event_type"],
            "payload": json.loads(row["payload_json"]),
            "created_at": row["created_at"],
        }
