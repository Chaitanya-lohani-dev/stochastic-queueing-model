"""Small SQLite-backed telemetry store."""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path


class TelemetryStore:
    def __init__(self, path: str = "data/telemetry.db"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                received_at TEXT NOT NULL,
                source TEXT NOT NULL,
                event_type TEXT NOT NULL,
                value REAL,
                payload TEXT NOT NULL
            )""")

    def _connect(self):
        connection = sqlite3.connect(self.path, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        return connection

    def insert(self, event: dict) -> dict:
        received_at = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(event, separators=(",", ":"), sort_keys=True)
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO telemetry(received_at, source, event_type, value, payload) VALUES (?, ?, ?, ?, ?)",
                (received_at, event["source"], event["event_type"], event.get("value"), payload),
            )
            return {"id": cursor.lastrowid, "received_at": received_at, **event}

    def recent(self, limit: int = 100) -> list[dict]:
        limit = max(1, min(int(limit), 1000))
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM telemetry ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"id": row["id"], "received_at": row["received_at"], **json.loads(row["payload"])} for row in rows]

    def latest(self, event_type: str, source: str | None = None) -> dict | None:
        query = "SELECT * FROM telemetry WHERE event_type = ?"
        params: list[str] = [event_type]
        if source:
            query += " AND source = ?"
            params.append(source)
        query += " ORDER BY id DESC LIMIT 1"
        with self._connect() as connection:
            row = connection.execute(query, params).fetchone()
        if row is None:
            return None
        return {"id": row["id"], "received_at": row["received_at"], **json.loads(row["payload"])}
