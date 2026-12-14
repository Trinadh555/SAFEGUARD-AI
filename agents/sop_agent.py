"""Agent 3: retrieve relevant SOP sections; never fabricate an SOP when retrieval fails."""
from __future__ import annotations

from backend.schemas.models import IntakeResult, RiskAssessment, RiskLevel, SOPResult
from rag.retriever import SOPRetriever

_LEVEL_QUERY = {
    "LOW": "supportive communication wellness resources initial intake",
    "MODERATE": "moderate risk human review encourage support escalation",
    "HIGH": "high risk priority human review escalation uncertainty",
    "CRITICAL": "critical emergency urgent safety guidance immediate review emergency services",
}


class SOPRetrievalAgent:
    name = "SOPRetrievalAgent"

    def __init__(self, retriever: SOPRetriever | None, top_k: int = 3):
        self.retriever, self.top_k = retriever, top_k

    def run(self, risk: RiskAssessment, intake: IntakeResult | None = None) -> SOPResult:
        try:
            if self.retriever is None:
                raise RuntimeError("SOP index not available")
            terms = [_LEVEL_QUERY[risk.level.value]]
            if risk.uncertain:
                terms.append("uncertainty ambiguous contradictory human review")
            if risk.level != RiskLevel.LOW or risk.uncertain:
                terms.append("human review escalation")
            if intake is not None and not intake.consent_to_review:
                terms.append("consent initial intake")
            if risk.level == RiskLevel.CRITICAL:
                terms.append("urgent safety workflow emergency guidance")
            terms.extend(f"{s.label} {s.category}" for s in risk.signals)
            refs = self.retriever.search(" ".join(terms), self.top_k)
            if not refs:
                raise LookupError("No relevant SOP chunks found")
            return SOPResult(references=refs, retrieval_ok=True, note=f"Retrieved {len(refs)} SOP sections.")
        except Exception as exc:
            return SOPResult(references=[], retrieval_ok=False, fallback_used=True,
                             note=f"SOP retrieval failed ({type(exc).__name__}). No SOP is cited; default conservative handling applies and human review is required.")