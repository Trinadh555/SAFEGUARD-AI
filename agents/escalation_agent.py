"""Agent 6: create review cases and manage review states. Never contacts anyone outside the system."""
from __future__ import annotations

from backend.database.db import Database, now_iso
from backend.schemas.models import (Decision, IntakeResult, ReviewCase, ReviewStatus, RiskAssessment, SOPResult)

TRANSITIONS = {
    ReviewStatus.PENDING: {ReviewStatus.APPROVED, ReviewStatus.REJECTED, ReviewStatus.RESOLVED},
    ReviewStatus.APPROVED: {ReviewStatus.RESOLVED},
    ReviewStatus.REJECTED: {ReviewStatus.RESOLVED},
    ReviewStatus.RESOLVED: set(),
}
ACTION_TO_STATUS = {"approve": ReviewStatus.APPROVED, "reject": ReviewStatus.REJECTED, "resolve": ReviewStatus.RESOLVED}
RECOMMENDED = {
    "CRITICAL": "Immediate trained-reviewer attention. Confirm urgent safety guidance was delivered; a human decides any real-world contact.",
    "HIGH": "Prioritised human review; assess need for outreach per SOP-003/SOP-004.",
    "MODERATE": "Standard-queue review; encourage appropriate human support.",
    "LOW": "Review for uncertainty or missing SOP only.",
}


class ReviewError(ValueError):
    pass


class HumanEscalationAgent:
    name = "HumanEscalationAgent"

    def __init__(self, db: Database):
        self.db = db

    def create_review(self, intake: IntakeResult, risk: RiskAssessment, sop: SOPResult, decision: Decision, mock_mode: bool) -> ReviewCase:
        refs = [f"{r.source} §{r.section}" for r in sop.references]
        signals = [s.label for s in risk.signals]
        summary = (f"Case {intake.case_id}: workflow category {decision.final_level.value} ({decision.workflow_path.value}). "
                   f"Signals: {', '.join(signals) or 'none'}. Confidence {risk.confidence:.2f}"
                   f"{'; UNCERTAIN: ' + ' '.join(risk.uncertainty_reasons) if risk.uncertain else ''}. "
                   f"SOP: {', '.join(refs) or 'none retrieved (fallback)'}. Raw message not included.")
        stamp = now_iso()
        notification = ("[MOCK] Simulated notification placed in internal reviewer queue. No real person or service contacted."
                        if mock_mode else "Internal reviewer queue entry created. No external contact made automatically.")
        review = ReviewCase(case_id=intake.case_id, priority=decision.review_priority, risk_level=decision.final_level,
                            summary=summary, signals=signals, sop_references=refs,
                            recommended_action=RECOMMENDED[decision.final_level.value], created_at=stamp, updated_at=stamp,
                            notification=notification)
        self.db.save_review(review.model_dump(mode="json"))
        return review

    def decide(self, case_id: str, action: str, note: str = "", reviewer_id: str = "reviewer-demo") -> ReviewCase:
        raw = self.db.get_review(case_id)
        if raw is None:
            raise KeyError(case_id)
        review = ReviewCase(**raw)
        target = ACTION_TO_STATUS.get(action)
        if target is None:
            raise ReviewError(f"Unknown action '{action}'")
        if target not in TRANSITIONS[review.status]:
            raise ReviewError(f"Cannot {action} a review that is {review.status.value}")
        stamp = now_iso()
        review.reviewer_notes.append({"timestamp": stamp, "reviewer_id": reviewer_id, "action": action, "note": note})
        review.status, review.updated_at, review.reviewer_id = target, stamp, reviewer_id
        self.db.save_review(review.model_dump(mode="json"))
        return review
