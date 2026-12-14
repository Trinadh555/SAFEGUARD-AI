import pytest
from pydantic import ValidationError

from agents.audit_agent import AuditAgent, sanitize
from agents.decision_agent import DecisionAgent
from agents.escalation_agent import HumanEscalationAgent, ReviewError
from agents.intake_agent import IntakeAgent
from agents.response_agent import ResponseGenerationAgent
from agents.risk_agent import RiskAssessmentAgent
from agents.sop_agent import SOPRetrievalAgent
from backend.database.db import Database
from backend.schemas.models import AssessRequest, RiskLevel, WorkflowPath
from llm.mock_provider import MockLLMProvider
from safety.guardrails import load_resources
from tests.conftest import BadResponseLLM, FailingLLM, FixedLLM
from config.settings import Settings

RESOURCES = load_resources(Settings().resources_path)[0]


def _run(msg, llm=None, retriever=None, consent=True):
    intake = IntakeAgent().run(AssessRequest(message=msg, consent_to_review=consent))
    risk = RiskAssessmentAgent(llm or MockLLMProvider()).run(intake)
    sop = SOPRetrievalAgent(retriever).run(risk)
    decision = DecisionAgent().run(intake, risk, sop)
    return intake, risk, sop, decision


# ---- intake
def test_intake_case_id_hash_and_redaction():
    r = IntakeAgent().run(AssessRequest(message="Call me on +91 98765 43210 or mail me@x.com, I'm stressed"))
    assert r.case_id.startswith("SG-") and len(r.case_id.split("-")) == 3
    assert "me@x.com" not in r.message and "98765" not in r.message and r.pii_redacted
    assert len(r.message_hash) == 16


def test_intake_validation_rejects_blank_and_oversized():
    with pytest.raises(ValidationError):
        AssessRequest(message="   ")
    with pytest.raises(ValidationError):
        AssessRequest(message="x" * 2001)


def test_intake_strips_control_chars_and_unique_ids():
    a = IntakeAgent().run(AssessRequest(message="hi\x00 there"))
    b = IntakeAgent().run(AssessRequest(message="hi there"))
    assert "\x00" not in a.message and a.case_id != b.case_id


# ---- risk
def test_risk_llm_low_confidence_cannot_suppress_critical():
    _, risk, _, d = _run("I am going to end my life tonight", llm=FixedLLM(RiskLevel.LOW, 0.01))
    assert risk.level == RiskLevel.CRITICAL and risk.llm_override_blocked and d.urgent_safety_workflow


def test_risk_llm_failure_falls_back_to_rules():
    _, risk, _, d = _run("I've been thinking about hurting myself", llm=FailingLLM())
    assert risk.level == RiskLevel.HIGH and risk.llm_failed and risk.uncertain and d.requires_human_review


def test_risk_llm_can_raise_level():
    _, risk, _, _ = _run("Just a normal day", llm=FixedLLM(RiskLevel.HIGH, 0.9))
    assert risk.level == RiskLevel.HIGH and risk.uncertain


def test_risk_output_schema_and_no_diagnosis():
    _, risk, _, _ = _run("I feel lonely")
    assert 0 <= risk.confidence <= 1 and risk.signals and "diagnos" not in risk.explanation.lower()


# ---- SOP
def test_sop_retrieval_has_source_and_section(retriever):
    _, risk, sop, _ = _run("I am going to end my life tonight", retriever=retriever)
    assert sop.retrieval_ok and sop.references
    assert all(r.source.startswith("SOP-") and r.section for r in sop.references)
    assert any("SOP-005" in r.source or "SOP-003" in r.source for r in sop.references)


def test_sop_retrieval_failure_never_fabricates():
    _, _, sop, d = _run("I feel stressed", retriever=None)
    assert not sop.retrieval_ok and sop.fallback_used and sop.references == [] and d.requires_human_review


def test_sop_all_topics_retrievable(retriever):
    for q, src in [("privacy data retention", "SOP-006"), ("audit log traceability", "SOP-007"), ("review states pending approved", "SOP-004")]:
        assert any(r.source.startswith(src) for r in retriever.search(q, 3))


def test_sop_docs_labelled_as_demo():
    from pathlib import Path
    for p in Path(Settings().sop_dir).glob("*.md"):
        assert "NOT AN APPROVED CLINICAL PROTOCOL" in p.read_text()


# ---- decision
@pytest.mark.parametrize("msg,level,path,review", [
    ("I am a bit stressed about a deadline", RiskLevel.LOW, WorkflowPath.SELF_SERVE, False),
    ("I feel lonely", RiskLevel.MODERATE, WorkflowPath.SUPPORTED_REVIEW, True),
    ("I feel hopeless", RiskLevel.HIGH, WorkflowPath.PRIORITY_REVIEW, True),
    ("I am going to kill myself tonight", RiskLevel.CRITICAL, WorkflowPath.URGENT_SAFETY, True),
])
def test_decision_policy(msg, level, path, review, retriever):
    _, _, _, d = _run(msg, retriever=retriever)
    assert (d.final_level, d.workflow_path, d.requires_human_review) == (level, path, review)


def test_decision_consent_respected_only_for_optional_review(retriever):
    assert not _run("I feel lonely", retriever=retriever, consent=False)[3].requires_human_review
    assert _run("I feel hopeless", retriever=retriever, consent=False)[3].requires_human_review


# ---- response
def test_critical_response_is_safety_template_with_verified_resources(retriever):
    _, risk, sop, d = _run("I am going to end my life tonight", retriever=retriever)
    out = ResponseGenerationAgent(MockLLMProvider(), RESOURCES).run(risk, d, sop)
    assert out.generated_by == "safety-template" and "emergency services" in out.message.lower()
    assert {r.contact for r in out.resources} <= {r.contact for r in RESOURCES}


def test_response_guardrail_replaces_unsafe_llm_text(retriever):
    _, risk, sop, d = _run("I feel lonely", llm=BadResponseLLM(RiskLevel.MODERATE), retriever=retriever)
    out = ResponseGenerationAgent(BadResponseLLM(), RESOURCES).run(risk, d, sop)
    assert out.generated_by == "template-fallback" and out.guardrail_flags
    assert "sertraline" not in out.message and "555" not in out.message


def test_response_llm_failure_uses_template(retriever):
    _, risk, sop, d = _run("I feel lonely", retriever=retriever)
    out = ResponseGenerationAgent(FailingLLM(), RESOURCES).run(risk, d, sop)
    assert out.generated_by == "template-fallback" and out.message


def test_low_response_has_no_crisis_resources(retriever):
    _, risk, sop, d = _run("a bit stressed", retriever=retriever)
    assert ResponseGenerationAgent(MockLLMProvider(), RESOURCES).run(risk, d, sop).resources == []


# ---- escalation
def test_escalation_review_and_state_machine(tmp_path, retriever):
    db = Database(str(tmp_path / "e.db"))
    agent = HumanEscalationAgent(db)
    intake, risk, sop, d = _run("I feel hopeless", retriever=retriever)
    rv = agent.create_review(intake, risk, sop, d, mock_mode=True)
    assert rv.status.value == "pending" and "[MOCK]" in rv.notification and "SOP-" in rv.summary
    assert intake.message not in rv.summary  # raw message excluded
    assert agent.decide(intake.case_id, "approve", "ok").status.value == "approved"
    with pytest.raises(ReviewError):
        agent.decide(intake.case_id, "reject")
    assert agent.decide(intake.case_id, "resolve", "done").status.value == "resolved"
    with pytest.raises(ReviewError):
        agent.decide(intake.case_id, "approve")
    with pytest.raises(KeyError):
        agent.decide("nope", "approve")
    assert len(db.get_review(intake.case_id)["reviewer_notes"]) == 2


# ---- audit
def test_audit_sanitize_drops_sensitive_keys(tmp_path):
    assert sanitize({"message": "secret", "ok": 1, "n": {"text": "x", "k": 2}}) == {"ok": 1, "n": {"k": 2}}
    db = Database(str(tmp_path / "a.db"))
    e = AuditAgent(db).record("C1", "A", "act", "why", "S", details={"message": "private", "x": 1})
    assert e.id and e.details == {"x": 1} and "private" not in str(db.get_audit("C1"))
