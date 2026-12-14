"""Agent 5: user-facing response. CRITICAL = deterministic safety-first template; others = LLM text behind guardrails."""
from __future__ import annotations

from backend.schemas.models import Decision, Resource, ResponseOutput, RiskAssessment, RiskLevel, SOPResult
from llm.base import LLMProvider
from llm.mock_provider import SUPPORT_TEMPLATES
from safety import guardrails

CRITICAL_TEXT = (
    "I'm really concerned about your safety right now, and I'm glad you reached out. "
    "Please contact your local emergency services immediately, or go to the nearest emergency department. "
    "If you can, tell someone near you and ask them to stay with you right now. "
    "You don't have to handle this alone, and a trained human reviewer has been alerted within this system."
)
REVIEW_NOTE = " A trained human reviewer will look at this case."


class ResponseGenerationAgent:
    name = "ResponseGenerationAgent"

    def __init__(self, llm: LLMProvider, resources: list[Resource]):
        self.llm, self.resources = llm, resources

    def run(self, risk: RiskAssessment, decision: Decision, sop: SOPResult) -> ResponseOutput:
        level, flags = decision.final_level, []
        if level == RiskLevel.CRITICAL:
            return ResponseOutput(message=CRITICAL_TEXT, resources=self._select(level), generated_by="safety-template")

        generated_by = self.llm.name
        try:
            text = self.llm.generate_response(level, [s.label for s in risk.signals], sop.references).strip()
        except Exception as exc:
            text, generated_by = SUPPORT_TEMPLATES[level if level in SUPPORT_TEMPLATES else RiskLevel.HIGH], "template-fallback"
            flags.append(f"llm_failure:{type(exc).__name__}")
        violations = guardrails.validate_response(text, self.resources)
        if violations:
            flags += [f"guardrail:{v}" for v in violations]
            text, generated_by = SUPPORT_TEMPLATES[level if level in SUPPORT_TEMPLATES else RiskLevel.HIGH], "template-fallback"
        if decision.requires_human_review:
            text += REVIEW_NOTE
        return ResponseOutput(message=text, resources=self._select(level, risk), generated_by=generated_by, guardrail_flags=flags)

    def _select(self, level: RiskLevel, risk: RiskAssessment | None = None) -> list[Resource]:
        if level == RiskLevel.LOW:
            return []
        if level == RiskLevel.MODERATE:
            has_physical_panic = bool(
                risk and any("panic" in s.evidence.lower() or "breathe" in s.evidence.lower() for s in risk.signals)
            )
            if not has_physical_panic:
                return [r for r in self.resources if "emergency" not in r.name.lower()]
        return list(self.resources)