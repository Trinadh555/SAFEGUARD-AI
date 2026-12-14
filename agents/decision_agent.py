"""Agent 4: deterministic SOP policy. Safety rules override anything the LLM says."""
from __future__ import annotations

from backend.schemas.models import Decision, IntakeResult, RiskAssessment, RiskLevel, SOPResult, WorkflowPath

POLICY = {
    RiskLevel.LOW: (WorkflowPath.SELF_SERVE, ["provide_supportive_information", "offer_wellness_resources"], False, "none"),
    RiskLevel.MODERATE: (WorkflowPath.SUPPORTED_REVIEW, ["encourage_human_support", "queue_human_review"], True, "normal"),
    RiskLevel.HIGH: (WorkflowPath.PRIORITY_REVIEW, ["prioritize_human_review", "share_verified_support_resources"], True, "high"),
    RiskLevel.CRITICAL: (WorkflowPath.URGENT_SAFETY, ["trigger_urgent_safety_workflow", "encourage_emergency_services",
                                                         "immediate_human_review"], True, "urgent"),
}


class DecisionAgent:
    name = "DecisionAgent"

    def run(self, intake: IntakeResult, risk: RiskAssessment, sop: SOPResult) -> Decision:
        level = risk.level
        path, actions, review, priority = POLICY[level]
        actions = list(actions)
        reasons = [f"Policy for {level.value}: {path.value}."]

        concerning_signals = [s for s in risk.signals if s.severity.rank >= RiskLevel.MODERATE.rank]
        low_confidence_with_signals = bool(risk.signals) and risk.confidence < 0.65

        if risk.llm_override_blocked:
            reasons.append("LLM suggested a lower level; safety rules kept the higher level.")
        if risk.uncertain:
            reasons.append("Uncertainty present: human review required rather than lowering urgency.")
            review = True
        if len(concerning_signals) >= 2:
            reasons.append(f"Multiple concerning signals ({len(concerning_signals)}) require human review.")
            review = True
        if low_confidence_with_signals:
            reasons.append(f"Low assessment confidence ({risk.confidence:.2f}) with detected signals requires human review.")
            review = True
        if not sop.retrieval_ok:
            reasons.append("SOP retrieval failed: human review required.")
            review = True
        if risk.llm_failed:
            reasons.append("LLM unavailable: decision made from deterministic rules only.")

        if review and level == RiskLevel.LOW:
            path = WorkflowPath.SUPPORTED_REVIEW
            if "encourage_human_support" not in actions:
                actions.append("encourage_human_support")
        if review:
            if priority == "none":
                priority = "normal"
            if "queue_human_review" not in actions and level in (RiskLevel.LOW, RiskLevel.MODERATE):
                actions.append("queue_human_review")

        if (
            review
            and not intake.consent_to_review
            and level in (RiskLevel.LOW, RiskLevel.MODERATE)
            and not risk.uncertain
            and len(concerning_signals) < 2
            and not low_confidence_with_signals
            and sop.retrieval_ok
        ):
            review, priority = False, "none"
            actions = [a for a in actions if a != "queue_human_review"]
            reasons.append("Person did not consent to review; no review case created (SOP-001 1.3).")

        return Decision(final_level=level, workflow_path=path, actions=actions, requires_human_review=review,
                        urgent_safety_workflow=level == RiskLevel.CRITICAL, review_priority=priority,
                        reasons=reasons, llm_overridden=risk.llm_override_blocked)