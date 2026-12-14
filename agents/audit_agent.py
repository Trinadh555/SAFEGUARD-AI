"""Agent 7: append-only audit trail. Never stores raw message content."""
from __future__ import annotations

from typing import Any, Optional

from backend.database.db import Database, now_iso
from backend.schemas.models import AuditEntry

_FORBIDDEN_KEYS = {"message", "raw_message", "text", "content", "context", "excerpt"}


def sanitize(details: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in details.items():
        if k.lower() in _FORBIDDEN_KEYS:
            continue
        out[k] = sanitize(v) if isinstance(v, dict) else v
    return out


class AuditAgent:
    name = "AuditAgent"

    def __init__(self, db: Database):
        self.db = db

    def record(self, case_id: str, agent: str, action: str, reason: str, workflow_status: str,
               sop_references: Optional[list[str]] = None, details: Optional[dict[str, Any]] = None) -> AuditEntry:
        entry = AuditEntry(case_id=case_id, agent=agent, action=action, reason=reason, workflow_status=workflow_status,
                           timestamp=now_iso(), sop_references=sop_references or [], details=sanitize(details or {}))
        entry.id = self.db.add_audit(entry.model_dump())
        return entry

    def trail(self, case_id: str) -> list[AuditEntry]:
        return [AuditEntry(**r) for r in self.db.get_audit(case_id)]
