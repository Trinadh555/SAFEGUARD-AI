"""SQLite persistence: cases, review cases, audit log and workflow state."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
  case_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, mock_mode INTEGER NOT NULL, scenario_id TEXT,
  message_hash TEXT, message_length INTEGER, message_excerpt TEXT, risk_level TEXT, workflow_status TEXT,
  requires_review INTEGER DEFAULT 0, signals TEXT DEFAULT '[]', result_json TEXT);
CREATE TABLE IF NOT EXISTS reviews (
  case_id TEXT PRIMARY KEY, status TEXT NOT NULL, priority TEXT, risk_level TEXT, created_at TEXT, updated_at TEXT, review_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL, agent TEXT, action TEXT, reason TEXT,
  workflow_status TEXT, timestamp TEXT NOT NULL, sop_references TEXT DEFAULT '[]', details TEXT DEFAULT '{}');
CREATE INDEX IF NOT EXISTS idx_audit_case ON audit(case_id);
CREATE TABLE IF NOT EXISTS workflow_state (case_id TEXT PRIMARY KEY, updated_at TEXT, state_json TEXT NOT NULL);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str):
        self.path = path
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---- cases ----
    def upsert_case(self, **f: Any) -> None:
        cols = ["case_id", "created_at", "mock_mode", "scenario_id", "message_hash", "message_length", "message_excerpt",
                "risk_level", "workflow_status", "requires_review", "signals", "result_json"]
        vals = [f.get(c) for c in cols]
        with self._conn() as c:
            c.execute(f"INSERT OR REPLACE INTO cases ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)

    def update_case_status(self, case_id: str, status: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE cases SET workflow_status=? WHERE case_id=?", (status, case_id))

    def get_case(self, case_id: str) -> Optional[dict]:
        with self._conn() as c:
            row = c.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
        return dict(row) if row else None

    def list_cases(self, limit: int = 50, level: Optional[str] = None) -> list[dict]:
        q, args = "SELECT * FROM cases", []
        if level:
            q += " WHERE risk_level=?"
            args.append(level)
        q += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
        args.append(limit)
        with self._conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    def stats(self) -> dict:
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
            levels = {r[0]: r[1] for r in c.execute("SELECT risk_level, COUNT(*) FROM cases GROUP BY risk_level")}
            statuses = {r[0]: r[1] for r in c.execute("SELECT status, COUNT(*) FROM reviews GROUP BY status")}
            esc_levels = {r[0]: r[1] for r in c.execute("SELECT risk_level, COUNT(*) FROM reviews GROUP BY risk_level")}
        return {"total_cases": total,
                "by_level": {k: levels.get(k, 0) for k in ("LOW", "MODERATE", "HIGH", "CRITICAL")},
                "review_status": {k: statuses.get(k, 0) for k in ("pending", "approved", "rejected", "resolved")},
                "escalated_by_level": {k: esc_levels.get(k, 0) for k in ("LOW", "MODERATE", "HIGH", "CRITICAL")},
                "total_escalated": sum(statuses.values()),
                "pending_reviews": statuses.get("pending", 0)}

    # ---- reviews ----
    def save_review(self, review: dict) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?,?,?)",
                      (review["case_id"], review["status"], review["priority"], review["risk_level"],
                       review["created_at"], review["updated_at"], json.dumps(review)))

    def get_review(self, case_id: str) -> Optional[dict]:
        with self._conn() as c:
            row = c.execute("SELECT review_json FROM reviews WHERE case_id=?", (case_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def list_reviews(self, status: Optional[str] = None) -> list[dict]:
        q, args = "SELECT review_json FROM reviews", []
        if status:
            q += " WHERE status=?"
            args.append(status)
        q += " ORDER BY CASE risk_level WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1 WHEN 'MODERATE' THEN 2 ELSE 3 END, created_at ASC"
        with self._conn() as c:
            return [json.loads(r[0]) for r in c.execute(q, args).fetchall()]

    # ---- audit ----
    def add_audit(self, entry: dict) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO audit (case_id,agent,action,reason,workflow_status,timestamp,sop_references,details) VALUES (?,?,?,?,?,?,?,?)",
                (entry["case_id"], entry["agent"], entry["action"], entry["reason"], entry["workflow_status"],
                 entry["timestamp"], json.dumps(entry.get("sop_references", [])), json.dumps(entry.get("details", {}))))
            return int(cur.lastrowid)

    def get_audit(self, case_id: Optional[str] = None, limit: int = 500) -> list[dict]:
        q, args = "SELECT * FROM audit", []
        if case_id:
            q += " WHERE case_id=?"
            args.append(case_id)
        q += " ORDER BY id ASC LIMIT ?" if case_id else " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(q, args).fetchall()]
        for r in rows:
            r["sop_references"] = json.loads(r["sop_references"] or "[]")
            r["details"] = json.loads(r["details"] or "{}")
        return rows

    # ---- workflow state ----
    def save_state(self, case_id: str, state_json: str) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO workflow_state VALUES (?,?,?)", (case_id, now_iso(), state_json))

    def load_state(self, case_id: str) -> Optional[str]:
        with self._conn() as c:
            row = c.execute("SELECT state_json FROM workflow_state WHERE case_id=?", (case_id,)).fetchone()
        return row[0] if row else None

    # ---- retention / reset ----
    def purge_expired(self, retention_days: int) -> int:
        if retention_days <= 0:
            return 0
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat(timespec="seconds")
        with self._conn() as c:
            ids = [r[0] for r in c.execute("SELECT case_id FROM cases WHERE created_at < ?", (cutoff,)).fetchall()]
            for table in ("cases", "reviews", "audit", "workflow_state"):
                c.executemany(f"DELETE FROM {table} WHERE case_id=?", [(i,) for i in ids])
        return len(ids)

    def reset(self) -> None:
        with self._conn() as c:
            for table in ("cases", "reviews", "audit", "workflow_state"):
                c.execute(f"DELETE FROM {table}")
