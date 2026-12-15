"""SQLite (WAL) persistence for the broker. All state lives here so restarts are safe."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

SCHEMA = """
CREATE TABLE IF NOT EXISTS sim_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    client_key        TEXT UNIQUE,
    team              TEXT NOT NULL,
    gpus              INTEGER NOT NULL CHECK (gpus IN (1, 2, 4, 8)),
    priority          TEXT NOT NULL CHECK (priority IN ('high', 'normal', 'low')),
    estimated_minutes REAL NOT NULL CHECK (estimated_minutes > 0),
    actual_minutes    REAL NOT NULL CHECK (actual_minutes > 0),
    interruptible     INTEGER NOT NULL DEFAULT 0,
    status            TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    expected_outcome  TEXT NOT NULL DEFAULT 'succeeded' CHECK (expected_outcome IN ('succeeded', 'failed', 'cancelled')),
    submitted_at      REAL NOT NULL,
    started_at        REAL,
    finished_at       REAL,
    node_id           INTEGER,
    requeues          INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);

CREATE TABLE IF NOT EXISTS nodes (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    instance_type         TEXT NOT NULL,
    gpus                  INTEGER NOT NULL,
    hourly_rate           REAL NOT NULL,
    interruptible         INTEGER NOT NULL DEFAULT 0,
    status                TEXT NOT NULL CHECK (status IN ('launching', 'ready', 'draining', 'terminated')),
    will_fail             INTEGER NOT NULL DEFAULT 0,
    launched_at           REAL NOT NULL,
    boot_eta              REAL NOT NULL,
    ready_at              REAL,
    last_job_finished_at  REAL,
    interrupt_at          REAL,
    terminated_at         REAL,
    termination_reason    TEXT
);
CREATE INDEX IF NOT EXISTS idx_nodes_status ON nodes(status);

CREATE TABLE IF NOT EXISTS job_allocations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      INTEGER NOT NULL REFERENCES jobs(id),
    node_id     INTEGER NOT NULL REFERENCES nodes(id),
    team        TEXT NOT NULL,
    gpus        INTEGER NOT NULL,
    started_at  REAL NOT NULL,
    ended_at    REAL,
    end_reason  TEXT
);
CREATE INDEX IF NOT EXISTS idx_alloc_node ON job_allocations(node_id);

CREATE TABLE IF NOT EXISTS billing_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id         INTEGER NOT NULL REFERENCES nodes(id),
    kind            TEXT NOT NULL,
    at              REAL NOT NULL,
    billed_seconds  REAL NOT NULL DEFAULT 0,
    amount          REAL NOT NULL DEFAULT 0,
    detail          TEXT
);
"""


class Database:
    def __init__(self, path: str = ":memory:") -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._depth = 0
        self.conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self.conn.execute("INSERT OR IGNORE INTO sim_state(key, value) VALUES ('clock', '0.0')")

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Re-entrant transaction: only the outermost scope begins/commits."""
        with self._lock:
            outermost = self._depth == 0
            if outermost:
                self.conn.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield
            except BaseException:
                self._depth -= 1
                if outermost:
                    self.conn.execute("ROLLBACK")
                raise
            else:
                self._depth -= 1
                if outermost:
                    self.conn.execute("COMMIT")

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self.conn.execute(sql, params)

    def all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(sql, params).fetchone()
            return dict(row) if row else None

    def get_clock(self) -> float:
        row = self.one("SELECT value FROM sim_state WHERE key='clock'")
        return float(row["value"])  # type: ignore[index]

    def set_clock(self, t: float) -> None:
        self.execute("UPDATE sim_state SET value=? WHERE key='clock'", (repr(float(t)),))

    def close(self) -> None:
        with self._lock:
            self.conn.close()
