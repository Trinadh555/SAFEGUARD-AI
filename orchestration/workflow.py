"""LangGraph workflow: sequential agents, risk-based routing, human-review checkpoint, error fallback, state persistence."""
from __future__ import annotations

from typing import Callable

from langgraph.graph import END, StateGraph

from agents.audit_agent import AuditAgent
from agents.decision_agent import POLICY, DecisionAgent
from agents.escalation_agent import HumanEscalationAgent
from agents.intake_agent import IntakeAgent, new_case_id
from agents.response_agent import CRITICAL_TEXT, ResponseGenerationAgent
from agents.risk_agent import RiskAssessmentAgent
from agents.sop_agent import SOPRetrievalAgent
from backend.database.db import Database, now_iso
from backend.schemas.models import (AssessRequest, AssessResponse, Decision, IntakeResult, Resource, ResponseOutput,
                                    RiskAssessment, RiskLevel, Signal, SOPResult)
from llm.base import LLMProvider
from llm.mock_provider import SUPPORT_TEMPLATES
from orchestration.state import WorkflowState
from rag.retriever import SOPRetriever
from safety import rules


class SafeguardWorkflow:
    def __init__(self, db: Database, llm: LLMProvider, retriever: SOPRetriever | None, resources: list[Resource],
                 mock_mode: bool = True, top_k: int = 3, store_excerpt: bool = False):
        self.db, self.llm, self.mock_mode, self.resources, self.store_excerpt = db, llm, mock_mode, resources, store_excerpt
        self.intake_agent = IntakeAgent()
        self.risk_agent = RiskAssessmentAgent(llm)
        self.sop_agent = SOPRetrievalAgent(retriever, top_k)
        self.decision_agent = DecisionAgent()
        self.response_agent = ResponseGenerationAgent(llm, resources)
        self.escalation_agent = HumanEscalationAgent(db)
        self.audit = AuditAgent(db)
        self.graph = self._build()

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(WorkflowState)
        for name, fn in {"intake": self._intake, "risk": self._risk, "sop": self._sop, "decision": self._decision,
                         "urgent_safety": self._urgent, "response": self._response, "escalation": self._escalate,
                         "human_review_checkpoint": self._checkpoint, "finalize": self._finalize}.items():
            g.add_node(name, self._guard(name, fn))
        g.add_node("fallback", self._fallback)
        g.set_entry_point("intake")
        ok = lambda nxt: (lambda s: "fallback" if s.failed else nxt)  # noqa: E731
        g.add_conditional_edges("intake", ok("risk"), {"risk": "risk", "fallback": "fallback"})
        g.add_conditional_edges("risk", ok("sop"), {"sop": "sop", "fallback": "fallback"})
        g.add_conditional_edges("sop", ok("decision"), {"decision": "decision", "fallback": "fallback"})
        g.add_conditional_edges("decision", self._route_after_decision,
                                {"urgent_safety": "urgent_safety", "response": "response", "fallback": "fallback"})
        g.add_conditional_edges("urgent_safety", ok("response"), {"response": "response", "fallback": "fallback"})
        g.add_conditional_edges("response", self._route_after_response,
                                {"escalation": "escalation", "finalize": "finalize", "fallback": "fallback"})
        g.add_conditional_edges("escalation", ok("human_review_checkpoint"),
                                {"human_review_checkpoint": "human_review_checkpoint", "fallback": "fallback"})
        g.add_edge("human_review_checkpoint", "finalize")
        g.add_edge("finalize", END)
        g.add_edge("fallback", END)
        return g.compile()

    @staticmethod
    def _route_after_decision(s: WorkflowState) -> str:
        if s.failed:
            return "fallback"
        return "urgent_safety" if s.decision.final_level == RiskLevel.CRITICAL else "response"

    @staticmethod
    def _route_after_response(s: WorkflowState) -> str:
        if s.failed:
            return "fallback"
        return "escalation" if s.decision.requires_human_review else "finalize"

    def _persist_state(self, state: WorkflowState) -> None:
        if not state.intake:
            return
        to_save = state
        if not self.store_excerpt:
            omitted = f"[OMITTED; hash={state.intake.message_hash}]"
            to_save = state.model_copy(
                update={
                    "request": state.request.model_copy(update={"message": omitted, "context": None}),
                    "intake": state.intake.model_copy(update={"message": omitted, "context": None}),
                }
            )
        self.db.save_state(state.intake.case_id, to_save.model_dump_json())  # state persistence

    def _guard(self, name: str, fn: Callable[[WorkflowState], dict]):
        def node(state: WorkflowState) -> dict:
            try:
                updates = fn(state)
                updates["trace"] = state.trace + [name]
                if state.intake or updates.get("intake"):
                    self._persist_state(state.model_copy(update=updates))
                return updates
            except Exception as exc:  # error handling -> fallback node
                msg = f"{name}: {type(exc).__name__}: {exc}"
                if state.intake:
                    self.audit.record(state.intake.case_id, "Orchestrator", f"{name}_error", msg, "ERROR")
                return {"failed": True, "errors": state.errors + [msg], "trace": state.trace + [f"{name}(error)"]}
        return node

    # ------------------------------------------------------------------ nodes
    def _intake(self, s: WorkflowState) -> dict:
        intake = self.intake_agent.run(s.request)
        self.audit.record(intake.case_id, "IntakeAgent", "case_created",
                          "Input validated, identifiers redacted, case ID assigned.", "IN_PROGRESS",
                          details={"message_length": intake.message_length, "pii_redacted": intake.pii_redacted,
                                   "consent_to_review": intake.consent_to_review, "mock_mode": self.mock_mode,
                                   "scenario_id": intake.scenario_id})
        return {"intake": intake, "status": "IN_PROGRESS"}

    def _risk(self, s: WorkflowState) -> dict:
        risk = self.risk_agent.run(s.intake)
        self.audit.record(s.intake.case_id, "RiskAssessmentAgent", "risk_classified", risk.explanation, "IN_PROGRESS",
                          details={"final_level": risk.level.value, "rules_level": risk.rules_level.value,
                                   "llm_level": risk.llm_level.value if risk.llm_level else None,
                                   "llm_failed": risk.llm_failed, "llm_override_blocked": risk.llm_override_blocked,
                                   "signals": [x.id for x in risk.signals], "uncertain": risk.uncertain,
                                   "confidence": risk.confidence})
        return {"risk": risk}

    def _sop(self, s: WorkflowState) -> dict:
        sop = self.sop_agent.run(s.risk)
        refs = [f"{r.source} §{r.section}" for r in sop.references]
        self.audit.record(s.intake.case_id, "SOPRetrievalAgent", "sop_retrieved" if sop.retrieval_ok else "sop_retrieval_fallback",
                          sop.note, "IN_PROGRESS", sop_references=refs, details={"retrieval_ok": sop.retrieval_ok})
        return {"sop": sop}

    def _decision(self, s: WorkflowState) -> dict:
        d = self.decision_agent.run(s.intake, s.risk, s.sop)
        self.audit.record(s.intake.case_id, "DecisionAgent", "decision_made", " ".join(d.reasons), "IN_PROGRESS",
                          sop_references=[f"{r.source} §{r.section}" for r in s.sop.references],
                          details={"final_level": d.final_level.value, "path": d.workflow_path.value, "actions": d.actions,
                                   "requires_human_review": d.requires_human_review, "llm_overridden": d.llm_overridden})
        return {"decision": d}

    def _urgent(self, s: WorkflowState) -> dict:
        self.audit.record(s.intake.case_id, "DecisionAgent", "urgent_safety_workflow_triggered",
                          "CRITICAL category: safety guidance takes priority over conversation (SOP-005 §5.1).", "URGENT_SAFETY",
                          details={"external_contact": "none (system never contacts emergency services automatically)"})
        return {"status": "URGENT_SAFETY"}

    def _response(self, s: WorkflowState) -> dict:
        r = self.response_agent.run(s.risk, s.decision, s.sop)
        self.audit.record(s.intake.case_id, "ResponseGenerationAgent", "response_generated",
                          f"Generated by {r.generated_by}; guardrail flags: {r.guardrail_flags or 'none'}.", s.status,
                          details={"generated_by": r.generated_by, "guardrail_flags": r.guardrail_flags,
                                   "resources": [x.name for x in r.resources]})
        return {"response": r}

    def _escalate(self, s: WorkflowState) -> dict:
        review = self.escalation_agent.create_review(s.intake, s.risk, s.sop, s.decision, self.mock_mode)
        self.audit.record(s.intake.case_id, "HumanEscalationAgent", "review_case_created", review.notification,
                          "AWAITING_HUMAN_REVIEW", sop_references=review.sop_references,
                          details={"priority": review.priority, "review_status": review.status.value})
        return {"review": review}

    def _checkpoint(self, s: WorkflowState) -> dict:
        self.audit.record(s.intake.case_id, "Orchestrator", "human_review_checkpoint",
                          "Workflow paused at human-in-the-loop checkpoint pending reviewer decision.", "AWAITING_HUMAN_REVIEW")
        return {"status": "AWAITING_HUMAN_REVIEW"}

    def _finalize(self, s: WorkflowState) -> dict:
        status = s.status if s.status == "AWAITING_HUMAN_REVIEW" else "COMPLETED"
        self.audit.record(s.intake.case_id, "AuditAgent", "workflow_finalized", f"Workflow ended with status {status}.", status,
                          details={"trace": s.trace + ["finalize"]})
        return {"status": status}

    def _fallback(self, s: WorkflowState) -> dict:
        """Conservative fallback: never lower urgency; always route to human review; keep rules-derived CRITICAL."""
        errors = list(s.errors)
        intake = s.intake
        try:
            if intake is None:
                intake = IntakeResult(case_id=new_case_id(), message="",
                                      message_hash="n/a", message_length=0, consent_to_review=True, created_at=now_iso())
            level = RiskLevel.HIGH
            try:
                level = max([level, rules.evaluate(s.request.message).level], key=lambda x: x.rank)
            except Exception:
                pass
            risk = s.risk or RiskAssessment(
                level=level, signals=[Signal(id="fallback_conservative", label="Workflow error: conservative handling", severity=level, source="rule")],
                confidence=0.5, uncertain=True, uncertainty_reasons=["Workflow error; treated conservatively."],
                explanation=f"Workflow error; conservative category {level.value} applied.", rules_level=level)
            if risk.level.rank < level.rank:
                risk = risk.model_copy(update={"level": level})
            sop = s.sop or SOPResult(retrieval_ok=False, fallback_used=True, note="Workflow error before SOP retrieval; no SOP cited.")
            path, actions, _, priority = POLICY[risk.level]
            decision = Decision(final_level=risk.level, workflow_path=path, actions=list(actions), requires_human_review=True,
                                urgent_safety_workflow=risk.level == RiskLevel.CRITICAL,
                                review_priority="high" if priority in ("none", "normal") else priority,
                                reasons=["Fallback after error: human review required; urgency not lowered."])
            text = CRITICAL_TEXT if risk.level == RiskLevel.CRITICAL else SUPPORT_TEMPLATES[RiskLevel.HIGH if risk.level.rank < 2 else risk.level]
            response = ResponseOutput(message=text, resources=list(self.resources), generated_by="fallback-template",
                                      guardrail_flags=["fallback"])
            review = self.escalation_agent.create_review(intake, risk, sop, decision, self.mock_mode)
            self.audit.record(intake.case_id, "Orchestrator", "fallback_executed", "; ".join(errors) or "Workflow fallback.",
                              "FALLBACK_AWAITING_HUMAN_REVIEW", details={"errors": errors, "final_level": risk.level.value})
            updates = {"intake": intake, "risk": risk, "sop": sop, "decision": decision, "response": response, "review": review,
                       "status": "FALLBACK_AWAITING_HUMAN_REVIEW", "fallback_used": True, "trace": s.trace + ["fallback"], "errors": errors}
            self._persist_state(s.model_copy(update=updates))
            return updates
        except Exception as exc:  # last resort: report the error; nothing is silently dropped
            errors.append(f"fallback: {type(exc).__name__}: {exc}")
            return {"status": "FALLBACK_ERROR", "fallback_used": True, "errors": errors, "trace": s.trace + ["fallback(error)"]}

    # ------------------------------------------------------------------ public API
    def run(self, request: AssessRequest) -> AssessResponse:
        out = self.graph.invoke(WorkflowState(request=request, mock_mode=self.mock_mode))
        state = out if isinstance(out, WorkflowState) else WorkflowState.model_validate(out)
        resp = AssessResponse(
            case_id=state.intake.case_id if state.intake else "UNKNOWN", mock_mode=self.mock_mode, workflow_status=state.status,
            risk=state.risk, sop=state.sop, decision=state.decision, response=state.response, review=state.review,
            trace=state.trace, errors=state.errors, scenario_id=request.scenario_id)
        if state.intake:
            self._persist_case(state, resp)
        return resp

    def _persist_case(self, state: WorkflowState, resp: AssessResponse) -> None:
        i = state.intake
        excerpt = i.message[:120] if self.store_excerpt else None
        self.db.upsert_case(
            case_id=i.case_id, created_at=i.created_at, mock_mode=int(self.mock_mode), scenario_id=i.scenario_id,
            message_hash=i.message_hash, message_length=i.message_length, message_excerpt=excerpt,
            risk_level=resp.decision.final_level.value if resp.decision else None, workflow_status=resp.workflow_status,
            requires_review=int(bool(resp.review)), signals=__import__("json").dumps([x.label for x in (resp.risk.signals if resp.risk else [])]),
            result_json=resp.model_dump_json())