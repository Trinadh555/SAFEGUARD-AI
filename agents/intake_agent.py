"""Agent 1: validate input, redact identifiers, create case ID, capture optional context and consent."""
from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone

from backend.schemas.models import AssessRequest, IntakeResult

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PII = [
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),                    # email
    re.compile(r"(?<!\d)(?:\+?\d[\s().-]?){9,14}\d(?!\d)"),      # phone-like numbers
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),                        # SSN-like
]


def new_case_id() -> str:
    """Structured case ID: SG-YYYYMMDD-XXXXXXXX. Standalone so the fallback path never depends on the intake agent."""
    return f"SG-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:8].upper()}"


class IntakeError(ValueError):
    pass


def redact(text: str) -> tuple[str, bool]:
    changed = False
    for rx in _PII:
        text, n = rx.subn("[REDACTED]", text)
        changed = changed or n > 0
    return text, changed


class IntakeAgent:
    name = "IntakeAgent"

    def run(self, req: AssessRequest) -> IntakeResult:
        message = _CONTROL.sub("", req.message).strip()
        if not message:
            raise IntakeError("Message is empty after sanitisation")
        message, red1 = redact(message)
        context, red2 = (redact(_CONTROL.sub("", req.context).strip()) if req.context else (None, False))
        now = datetime.now(timezone.utc)
        return IntakeResult(
            case_id=new_case_id(),
            message=message,
            message_hash=hashlib.sha256(message.encode()).hexdigest()[:16],
            message_length=len(message),
            context=context or None,
            consent_to_review=req.consent_to_review,
            scenario_id=req.scenario_id,
            pii_redacted=red1 or red2,
            created_at=now.isoformat(timespec="seconds"),
        )
