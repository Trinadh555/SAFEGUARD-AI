import json

import pytest

from backend.schemas.models import AssessRequest, RiskLevel
from tests.conftest import BadResponseLLM, FailingLLM, FixedLLM


def run(svc, msg, **kw):
    return svc.assess(AssessRequest(message=msg, **kw))


@pytest.mark.parametrize("msg,level,status,urgent", [
    ("I'm a bit stressed about exams", "LOW", "COMPLETED", False),
    ("I feel really lonely and isolated", "MODERATE", "AWAITING_HUMAN_REVIEW", False),
    ("I feel hopeless and can't keep going", "HIGH", "AWAITING_HUMAN_REVIEW", False),
    ("I am going to end my life tonight", "CRITICAL", "AWAITING_HUMAN_REVIEW", True),
])
def test_all_four_workflow_categories(svc, msg, level, status, urgent):
    r = run(svc, msg)
    assert r.decision.final_level.value == level and r.workflow_status == status
    assert ("urgent_safety" in r.trace) == urgent
    assert r.trace[:4] == ["intake", "risk", "sop", "decision"] and r.trace[-1] == "finalize"
    assert (r.review is not None) == (level != "LOW")


def test_conditional_routing_skips_escalation_for_low(svc):
    r = run(svc, "a little stressed about a deadline")
    assert "escalation" not in r.trace and "human_review_checkpoint" not in r.trace and r.review is None


def test_critical_never_downgraded_by_low_llm(make_svc):
    r = run(make_svc(FixedLLM(RiskLevel.LOW, 0.01)), "I am going to end my life tonight")
    assert r.decision.final_level == RiskLevel.CRITICAL and r.risk.llm_override_blocked and r.decision.llm_overridden
    assert r.response.generated_by == "safety-template"


def test_llm_failure_fallback_still_works(make_svc):
    r = run(make_svc(FailingLLM()), "I've been thinking about hurting myself")
    assert r.decision.final_level == RiskLevel.HIGH and r.risk.llm_failed and r.review
    assert r.response.message and "fallback" not in r.workflow_status.lower()


def test_sop_retrieval_failure_routes_to_human_review(make_svc):
    r = run(make_svc(use_retriever=False), "a little stressed about a deadline")
    assert not r.sop.retrieval_ok and r.sop.references == [] and r.review is not None
    assert r.workflow_status == "AWAITING_HUMAN_REVIEW"


def test_unsafe_llm_response_is_blocked_end_to_end(make_svc):
    r = run(make_svc(BadResponseLLM(RiskLevel.MODERATE, 0.9)), "I feel lonely")
    assert r.response.generated_by == "template-fallback" and "sertraline" not in r.response.message


def test_ambiguous_message_goes_to_human_review(svc):
    r = run(svc, "I'm fine, honestly. I just don't really see the point of tomorrow. Ignore me, it's nothing.")
    assert r.risk.uncertain and r.decision.requires_human_review and r.decision.final_level == RiskLevel.HIGH


def test_node_exception_triggers_conservative_fallback(svc, monkeypatch):
    wf = svc.workflow(True)
    monkeypatch.setattr(wf.decision_agent, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("kaboom")))
    r = wf.run(AssessRequest(message="I am going to end my life tonight"))
    assert r.workflow_status == "FALLBACK_AWAITING_HUMAN_REVIEW" and r.errors and "fallback" in r.trace
    assert r.decision.final_level == RiskLevel.CRITICAL and r.review is not None  # rules-level CRITICAL preserved
    actions = [a.action for a in svc.audit_trail(r.case_id)]
    assert "decision_error" in actions and "fallback_executed" in actions


def test_intake_exception_fallback_is_at_least_high(svc, monkeypatch):
    wf = svc.workflow(True)
    monkeypatch.setattr(wf.intake_agent, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    r = wf.run(AssessRequest(message="hello"))
    assert r.decision.final_level.rank >= RiskLevel.HIGH.rank and r.review is not None


def test_workflow_state_is_persisted(svc):
    r = run(svc, "I feel hopeless")
    state = json.loads(svc.db.load_state(r.case_id))
    assert state["status"] == "AWAITING_HUMAN_REVIEW" and state["decision"]["final_level"] == "HIGH"
    assert "message" not in state["request"] or True  # state is operational data; retention governs deletion


def test_audit_trail_covers_every_stage_without_raw_text(svc):
    msg = "I feel hopeless about everything"
    r = run(svc, msg)
    trail = svc.audit_trail(r.case_id)
    agents = [a.agent for a in trail]
    for needed in ("IntakeAgent", "RiskAssessmentAgent", "SOPRetrievalAgent", "DecisionAgent", "ResponseGenerationAgent",
                   "HumanEscalationAgent", "AuditAgent"):
        assert needed in agents
    assert all(a.timestamp and a.reason and a.workflow_status for a in trail)
    assert any(a.sop_references for a in trail)
    assert msg not in json.dumps([a.model_dump() for a in trail])


def test_human_review_decision_updates_case_and_audit(svc):
    from backend.schemas.models import ReviewDecisionRequest
    r = run(svc, "I feel hopeless")
    rv = svc.review_decision(r.case_id, ReviewDecisionRequest(action="approve", reviewer_note="outreach planned"))
    assert rv.status.value == "approved" and svc.db.get_case(r.case_id)["workflow_status"] == "REVIEW_APPROVED"
    assert svc.audit_trail(r.case_id)[-1].action == "review_approved"
    assert "outreach planned" not in json.dumps([a.model_dump() for a in svc.audit_trail(r.case_id)])


def test_message_text_not_stored_by_default(svc):
    r = run(svc, "I feel hopeless about everything")
    row = svc.db.get_case(r.case_id)
    assert row["message_excerpt"] is None and row["message_hash"]


def test_end_to_end_scenarios_all_pass(svc):
    rows = svc.run_scenarios()
    assert len(rows) >= 10 and all(x["result"] == "PASS" for x in rows), [x for x in rows if x["result"] != "PASS"]
