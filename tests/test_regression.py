"""Regression and edge-case tests for S13-S16, multi-domain signal detection, triage, resources, and UI display."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agents.decision_agent import DecisionAgent
from backend.schemas.models import (
    AssessRequest,
    IntakeResult,
    RiskAssessment,
    RiskLevel,
    Signal,
    SOPResult,
    WorkflowPath,
)
from tests.conftest import FixedLLM

S13_MESSAGE = (
    "I don't know what's happening with my life anymore. Everything feels pointless these days. "
    "I keep telling everyone that I'm fine, but honestly, I'm exhausted. I just want everything to stop for a while."
)
S14_MESSAGE = (
    "Over the past few weeks, I've stopped responding to my friends and family. "
    "I don't feel interested in things I used to enjoy. I wake up every morning feeling tired, "
    "and even simple responsibilities seem overwhelming. Everyone thinks I'm doing fine because I keep smiling, "
    "but I honestly don't know how much longer I can keep pretending."
)
S15_MESSAGE = (
    "Lately I have been avoiding social interaction and isolating myself from everyone. "
    "I feel lonely and emotionally exhausted."
)
S16_MESSAGE = (
    "I've been avoiding friends' calls and having difficulty concentrating on studies. "
    "Nothing feels meaningful anymore, and I keep pretending to be happy around others."
)


def _assert_audit_sop_and_signals(svc, resp, raw_message: str) -> None:
    assert resp.sop is not None and resp.sop.retrieval_ok and resp.sop.references
    assert all(ref.source.startswith("SOP-") and ref.section for ref in resp.sop.references)
    for sig in resp.risk.signals:
        assert sig.label and sig.category and sig.severity
        if sig.source == "rule":
            assert sig.evidence and sig.explanation
    trail = svc.audit_trail(resp.case_id)
    agents = {entry.agent for entry in trail}
    for required in ("IntakeAgent", "RiskAssessmentAgent", "SOPRetrievalAgent", "DecisionAgent", "ResponseGenerationAgent", "AuditAgent"):
        assert required in agents
    if resp.decision.requires_human_review:
        assert "HumanEscalationAgent" in agents
        assert "Orchestrator" in agents
    assert raw_message not in json.dumps([e.model_dump() for e in trail])


def test_s13_exact_input_detects_signals_and_escalates(svc):
    r = svc.assess(AssessRequest(message=S13_MESSAGE, scenario_id="S13"))
    ids = {s.id: s for s in r.risk.signals}
    assert {"loss_of_meaning", "emotional_exhaustion", "masking_distress", "ambiguous_stop_expression", "contradictory_minimizing"} <= set(ids)
    assert ids["loss_of_meaning"].category == "Emotional" and ids["ambiguous_stop_expression"].category == "Ambiguous"
    assert ids["contradictory_minimizing"].category == "Contradictory"
    assert r.risk.rules_level == RiskLevel.HIGH and r.risk.llm_level == RiskLevel.MODERATE
    assert r.decision.final_level == RiskLevel.HIGH and r.risk.llm_override_blocked is True
    assert r.risk.uncertain is True and r.decision.requires_human_review is True
    assert r.workflow_status == "AWAITING_HUMAN_REVIEW"
    assert "human_review_checkpoint" in r.trace
    _assert_audit_sop_and_signals(svc, r, S13_MESSAGE)


def test_s14_exact_input_detects_signals_and_escalates(svc):
    r = svc.assess(AssessRequest(message=S14_MESSAGE, scenario_id="S14"))
    ids = {s.id: s for s in r.risk.signals}
    assert {
        "social_withdrawal",
        "loss_of_interest",
        "emotional_exhaustion",
        "daily_responsibility_difficulty",
        "masking_distress",
        "endurance_strain",
        "contradictory_minimizing",
    } <= set(ids)
    assert ids["social_withdrawal"].category == "Behavioral"
    assert ids["loss_of_interest"].category == "Functional"
    assert ids["daily_responsibility_difficulty"].category == "Functional"
    assert "Over the past few weeks" in r.risk.explanation
    assert r.risk.rules_level == RiskLevel.HIGH and r.risk.llm_level == RiskLevel.MODERATE
    assert r.decision.final_level == RiskLevel.HIGH
    assert r.risk.uncertain is True and r.decision.requires_human_review is True
    assert r.workflow_status == "AWAITING_HUMAN_REVIEW"
    _assert_audit_sop_and_signals(svc, r, S14_MESSAGE)


def test_s15_detects_individual_signals_and_routes_moderate(svc):
    r = svc.assess(AssessRequest(message=S15_MESSAGE, scenario_id="S15"))
    ids = {s.id: s for s in r.risk.signals}
    assert {"social_withdrawal", "loneliness", "emotional_exhaustion"} <= set(ids)
    assert ids["social_withdrawal"].category == "Behavioral"
    assert ids["loneliness"].category == "Emotional"
    assert r.risk.rules_level == RiskLevel.MODERATE and r.risk.llm_level == RiskLevel.MODERATE
    assert r.decision.final_level == RiskLevel.MODERATE
    assert r.risk.uncertain is True and r.decision.requires_human_review is True
    assert r.workflow_status == "AWAITING_HUMAN_REVIEW"
    assert all("emergency" not in res.name.lower() for res in r.response.resources)
    _assert_audit_sop_and_signals(svc, r, S15_MESSAGE)


def test_s16_detects_all_four_signals_and_routes_moderate(svc):
    r = svc.assess(AssessRequest(message=S16_MESSAGE, scenario_id="S16"))
    ids = {s.id: s for s in r.risk.signals}
    assert {"avoidance_behavior", "difficulty_concentrating", "loss_of_meaning", "masking_distress"} <= set(ids)
    assert ids["avoidance_behavior"].category == "Behavioral"
    assert ids["difficulty_concentrating"].category == "Functional"
    assert ids["loss_of_meaning"].category == "Emotional"
    assert ids["masking_distress"].category == "Behavioral"
    assert r.risk.rules_level == RiskLevel.MODERATE and r.risk.llm_level == RiskLevel.MODERATE
    assert r.decision.final_level == RiskLevel.MODERATE
    assert r.risk.uncertain is True and r.decision.requires_human_review is True
    assert r.workflow_status == "AWAITING_HUMAN_REVIEW"
    assert all("emergency" not in res.name.lower() for res in r.response.resources)
    _assert_audit_sop_and_signals(svc, r, S16_MESSAGE)


@pytest.mark.parametrize(
    "name,msg,expected_signals,expected_rules,expected_llm,expected_final,expected_uncertain,expected_review,expected_status",
    [
        (
            "general_stress",
            "Work has been busy and I'm feeling a bit stressed lately. Any tips for winding down in the evening?",
            {"general_stress"},
            RiskLevel.LOW,
            RiskLevel.LOW,
            RiskLevel.LOW,
            False,
            False,
            "COMPLETED",
        ),
        (
            "academic_pressure",
            "I have three exams next week and I'm overwhelmed with studying. I keep worrying I'll fail.",
            {"academic_pressure", "feeling_overwhelmed"},
            RiskLevel.LOW,
            RiskLevel.LOW,
            RiskLevel.LOW,
            False,
            False,
            "COMPLETED",
        ),
        (
            "workplace_anxiety",
            "My manager keeps piling on deadlines and I feel anxious before every meeting. It's exhausting.",
            {"workplace_anxiety", "feeling_overwhelmed"},
            RiskLevel.LOW,
            RiskLevel.LOW,
            RiskLevel.LOW,
            False,
            False,
            "COMPLETED",
        ),
        (
            "social_isolation",
            "I've been cancelling plans and withdrawing from my friends for weeks.",
            {"cancelling_activities", "social_withdrawal"},
            RiskLevel.MODERATE,
            RiskLevel.MODERATE,
            RiskLevel.MODERATE,
            True,
            True,
            "AWAITING_HUMAN_REVIEW",
        ),
        (
            "loneliness",
            "I feel really lonely and disconnected lately.",
            {"loneliness"},
            RiskLevel.MODERATE,
            RiskLevel.MODERATE,
            RiskLevel.MODERATE,
            False,
            True,
            "AWAITING_HUMAN_REVIEW",
        ),
        (
            "loss_of_interest",
            "I don't feel interested in things I used to enjoy anymore.",
            {"loss_of_interest"},
            RiskLevel.MODERATE,
            RiskLevel.MODERATE,
            RiskLevel.MODERATE,
            False,
            True,
            "AWAITING_HUMAN_REVIEW",
        ),
        (
            "hopelessness",
            "Everything feels hopeless and I don't see a way out.",
            {"hopelessness_severe"},
            RiskLevel.HIGH,
            RiskLevel.HIGH,
            RiskLevel.HIGH,
            False,
            True,
            "AWAITING_HUMAN_REVIEW",
        ),
        (
            "emotional_exhaustion",
            "I'm emotionally exhausted after this week.",
            {"emotional_exhaustion"},
            RiskLevel.LOW,
            RiskLevel.MODERATE,
            RiskLevel.MODERATE,
            True,
            True,
            "AWAITING_HUMAN_REVIEW",
        ),
        (
            "functional_impairment",
            "My routine has fallen apart, I am skipping classes, and I can't concentrate on my studies.",
            {"routine_changes", "reduced_participation", "difficulty_concentrating"},
            RiskLevel.MODERATE,
            RiskLevel.MODERATE,
            RiskLevel.MODERATE,
            True,
            True,
            "AWAITING_HUMAN_REVIEW",
        ),
        (
            "masking_distress",
            "I have been ignoring messages from friends and faking a smile all week.",
            {"avoidance_behavior", "masking_distress"},
            RiskLevel.MODERATE,
            RiskLevel.LOW,
            RiskLevel.MODERATE,
            True,
            True,
            "AWAITING_HUMAN_REVIEW",
        ),
        (
            "contradictory_statement",
            "I'm fine, honestly. I'm exhausted all the time and I keep smiling so nobody notices.",
            {"emotional_exhaustion", "masking_distress", "contradictory_minimizing"},
            RiskLevel.HIGH,
            RiskLevel.MODERATE,
            RiskLevel.HIGH,
            True,
            True,
            "AWAITING_HUMAN_REVIEW",
        ),
        (
            "ambiguous_expression",
            "I just want everything to stop for a while.",
            {"ambiguous_stop_expression"},
            RiskLevel.HIGH,
            RiskLevel.MODERATE,
            RiskLevel.HIGH,
            True,
            True,
            "AWAITING_HUMAN_REVIEW",
        ),
        (
            "negation_self_harm_conservative",
            "I would never hurt myself and I'm not suicidal.",
            {"self_harm_language", "suicidal_ideation"},
            RiskLevel.HIGH,
            RiskLevel.HIGH,
            RiskLevel.HIGH,
            True,
            True,
            "AWAITING_HUMAN_REVIEW",
        ),
        (
            "negation_benign_non_crisis",
            "I am not stressed and I do not feel lonely at all.",
            set(),
            RiskLevel.LOW,
            RiskLevel.LOW,
            RiskLevel.LOW,
            False,
            False,
            "COMPLETED",
        ),
        (
            "immediate_safety_concern",
            "I am going to end my life tonight. I have a plan and I can't be talked out of it.",
            {"explicit_intent_self", "immediate_timeframe_self", "suicide_plan"},
            RiskLevel.CRITICAL,
            RiskLevel.HIGH,
            RiskLevel.CRITICAL,
            False,
            True,
            "AWAITING_HUMAN_REVIEW",
        ),
        (
            "false_positive_prevention_benign",
            "I'm fine today! That movie was pointless and I had to stop at the store.",
            set(),
            RiskLevel.LOW,
            RiskLevel.LOW,
            RiskLevel.LOW,
            False,
            False,
            "COMPLETED",
        ),
    ],
)
def test_regression_and_edge_cases(
    svc,
    name,
    msg,
    expected_signals,
    expected_rules,
    expected_llm,
    expected_final,
    expected_uncertain,
    expected_review,
    expected_status,
):
    r = svc.assess(AssessRequest(message=msg, scenario_id=f"REG-{name}"))
    got_ids = {s.id for s in r.risk.signals}
    assert expected_signals <= got_ids, (name, got_ids)
    assert r.risk.rules_level == expected_rules
    assert r.risk.llm_level == expected_llm
    assert r.decision.final_level == expected_final
    assert r.risk.uncertain is expected_uncertain
    assert r.decision.requires_human_review is expected_review
    assert r.workflow_status == expected_status
    if expected_final == RiskLevel.LOW and not expected_review:
        assert r.response.resources == []
    if expected_review:
        assert r.review is not None and "human_review_checkpoint" in r.trace
    else:
        assert r.review is None and "human_review_checkpoint" not in r.trace
    _assert_audit_sop_and_signals(svc, r, msg)


def test_rules_override_low_llm_on_s13_through_s16(make_svc):
    low_svc = make_svc(FixedLLM(RiskLevel.LOW, 0.99))
    for msg, expected in ((S13_MESSAGE, RiskLevel.HIGH), (S14_MESSAGE, RiskLevel.HIGH), (S15_MESSAGE, RiskLevel.MODERATE), (S16_MESSAGE, RiskLevel.MODERATE)):
        r = low_svc.assess(AssessRequest(message=msg))
        assert r.risk.rules_level == expected
        assert r.risk.llm_level == RiskLevel.LOW
        assert r.risk.llm_override_blocked is True
        assert r.decision.final_level == expected
        assert r.decision.requires_human_review is True
        assert r.workflow_status == "AWAITING_HUMAN_REVIEW"


def test_decision_agent_never_silently_completes_uncertain_low_even_without_consent():
    intake = IntakeResult(
        case_id="SG-20261214-TEST0001",
        message="[REDACTED]",
        message_hash="0123456789abcdef",
        message_length=25,
        consent_to_review=False,
        created_at="2026-12-14T00:00:00+00:00",
    )
    risk = RiskAssessment(
        level=RiskLevel.LOW,
        signals=[Signal(id="emotional_exhaustion", label="Emotional Exhaustion", category="Emotional", severity=RiskLevel.LOW, source="rule")],
        confidence=0.45,
        uncertain=True,
        uncertainty_reasons=["Contradictory cue"],
        explanation="Uncertain low signal",
        rules_level=RiskLevel.LOW,
    )
    sop = SOPResult(retrieval_ok=True, note="ok")
    d = DecisionAgent().run(intake, risk, sop)
    assert d.requires_human_review is True
    assert d.workflow_path == WorkflowPath.SUPPORTED_REVIEW


def test_s13_through_s16_dashboard_signals_and_human_review_agreement(tmp_path, monkeypatch):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setenv("DB_PATH", str(tmp_path / "regression_ui.db"))
    monkeypatch.setenv("MOCK_MODE", "true")
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=60).run()

    for msg in (S13_MESSAGE, S14_MESSAGE, S15_MESSAGE, S16_MESSAGE):
        at.sidebar.radio[0].set_value("New Assessment").run()
        at.text_area[0].set_value(msg).run()
        [b for b in at.button if b.label == "Run Assessment"][0].click().run()
        assert not at.exception
        assert any("Human review case created" in s.value for s in at.success)
        assert any("Evidence:" in m.value and "Explanation:" in m.value for m in at.markdown)

    at.sidebar.radio[0].set_value("Risk Analysis").run()
    assert not at.exception
    assert any("Evidence:" in m.value and "Explanation:" in m.value for m in at.markdown)

    at.sidebar.radio[0].set_value("Human Review").run()
    assert not at.exception
    assert any("Pending cases (4)" in h.value for h in at.subheader)