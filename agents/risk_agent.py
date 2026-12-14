"""Agent 2: risk assessment = deterministic rules (authoritative) + optional advisory LLM analysis."""
from __future__ import annotations

from backend.schemas.models import IntakeResult, RiskAssessment, Signal
from llm.base import LLMProvider
from safety import guardrails, rules


class RiskAssessmentAgent:
    name = "RiskAssessmentAgent"

    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def run(self, intake: IntakeResult) -> RiskAssessment:
        rr = rules.evaluate(intake.message)
        reasons = list(rr.uncertainty_reasons)
        llm_level = llm_conf = None
        llm_used = llm_failed = False
        extra_signals: list[Signal] = []
        llm_note = ""
        try:
            analysis = self.llm.analyze_risk(intake.message, intake.context)
            llm_used = True
            llm_level, llm_conf, llm_note = analysis.level, analysis.confidence, analysis.rationale
        except Exception as exc:  # any provider failure -> deterministic fallback
            llm_failed = True
            reasons.append(f"LLM analysis unavailable ({type(exc).__name__}); deterministic rules used alone.")

        final, blocked = guardrails.merge_levels(rr.level, llm_level)
        if llm_level is not None and llm_level.rank > rr.level.rank:
            extra_signals.append(
                Signal(
                    id="llm_elevated",
                    label="Model Suggested Higher Concern",
                    category="Advisory",
                    severity=llm_level,
                    source="llm",
                    evidence="N/A (advisory model output)",
                    explanation="Advisory model suggested a higher workflow category than deterministic rules; safer level retained.",
                )
            )
            reasons.append("LLM suggested a higher level than the rules; the higher (safer) level was kept.")

        uncertain = rr.uncertain or llm_failed or bool(extra_signals)
        confidence = rr.confidence if not uncertain or rr.uncertain else min(rr.confidence, 0.7)

        parts = [f"Deterministic rules classified this as {rr.level.value}"]
        if rr.signals:
            parts.append("based on: " + ", ".join(f"{s.label} [{s.category}/{s.severity.value}]" for s in rr.signals))
        else:
            parts.append("with no safety signals detected")
        if rr.context_notes:
            parts.append("context: " + " ".join(rr.context_notes))
        if llm_used:
            parts.append(f"LLM ({self.llm.name}) advised {llm_level.value} at confidence {llm_conf:.2f}; advisory only"
                         + ("; its lower suggestion was overridden by the safety rules" if blocked else ""))
        explanation = "; ".join(parts) + f". Final workflow category: {final.value}."
        return RiskAssessment(
            level=final, signals=rr.signals + extra_signals, confidence=round(confidence, 2), uncertain=uncertain,
            uncertainty_reasons=reasons, explanation=explanation, rules_level=rr.level, llm_level=llm_level,
            llm_confidence=llm_conf, llm_used=llm_used, llm_failed=llm_failed, llm_override_blocked=blocked)